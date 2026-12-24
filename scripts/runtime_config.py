#!/usr/bin/env python3
"""Cross-platform runtime paths resolved from environment, external config, and system defaults.

Priority: environment variable > JSON config file > platform defaults / PATH lookup.
The JSON config file lives OUTSIDE the repository (never committed), at:
  - PHOTO_CONFIG environment variable (explicit path), else
  - Windows: %LOCALAPPDATA%\\PhotoGradeRetouch\\config.json
  - POSIX:   ~/.config/photo-grade-retouch/config.json
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Iterable


def _config_path() -> Path:
    explicit = os.environ.get("PHOTO_CONFIG", "").strip()
    if explicit:
        return Path(explicit).expanduser().resolve()
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        return base / "PhotoGradeRetouch" / "config.json"
    return Path.home() / ".config" / "photo-grade-retouch" / "config.json"


def _load_config() -> dict[str, object]:
    path = _config_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON in runtime config file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"Runtime config file must contain a JSON object: {path}")
    return data


def config_file_path() -> Path:
    return _config_path()


def _first_env(names: Iterable[str]) -> str | None:
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return None


def _pick_path(
    env_names: Iterable[str],
    cfg: dict[str, object],
    key: str,
    candidates: Iterable[Path] = (),
    *,
    must_exist: bool = True,
    is_dir: bool = False,
) -> Path | None:
    raw = _first_env(env_names)
    if raw:
        return Path(raw).expanduser()
    value = cfg.get(key)
    if isinstance(value, str) and value.strip():
        return Path(value.strip()).expanduser()
    for candidate in candidates:
        if not must_exist:
            return candidate
        if (candidate.is_dir() if is_dir else candidate.is_file()):
            return candidate
    return None


def _which(names: Iterable[str]) -> Path | None:
    for name in names:
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


def _find_glob(base: Path, pattern: str, relative: str = "") -> Path | None:
    if not base.is_dir():
        return None
    matches = sorted(base.glob(pattern), reverse=True)
    for match in matches:
        candidate = match / relative if relative else match
        if candidate.is_file():
            return candidate
    return None


CFG = _load_config()

_default_tool_home = Path.home() / ".photo-grade-retouch"
TOOL_HOME = _pick_path(["PHOTO_TOOL_HOME"], CFG, "tool_home", [], must_exist=False) or _default_tool_home

MODEL_HOME = TOOL_HOME / "models"
MEDIAPIPE_MODEL_DIR = MODEL_HOME / "mediapipe"

_darktable_candidates: list[Path] = []
if os.name == "nt":
    _darktable_candidates += [
        Path(r"C:\Program Files\darktable\bin\darktable-cli.exe"),
        Path(r"C:\Program Files (x86)\darktable\bin\darktable-cli.exe"),
    ]
else:
    _darktable_candidates += [Path("/usr/bin/darktable-cli"), Path("/usr/local/bin/darktable-cli"), Path("/opt/homebrew/bin/darktable-cli")]
DARKTABLE = (
    _pick_path(["PHOTO_DARKTABLE", "DARKTABLE_CLI"], CFG, "darktable_cli")
    or _which(["darktable-cli"])
    or _pick_path([], CFG, "darktable_cli_missing", _darktable_candidates, must_exist=True)
    or _darktable_candidates[0]
)

_exiftool_candidates = [
    TOOL_HOME / "exiftool" / "exiftool.exe",
    Path(r"C:\Program Files\ExifTool\exiftool.exe"),
    Path(r"C:\Program Files (x86)\ExifTool\exiftool.exe"),
    Path("/usr/bin/exiftool"),
    Path("/usr/local/bin/exiftool"),
]
EXIFTOOL = (
    _pick_path(["PHOTO_EXIFTOOL", "EXIFTOOL"], CFG, "exiftool")
    or _which(["exiftool", "exiftool.exe"])
    or next((p for p in _exiftool_candidates if p.is_file()), _exiftool_candidates[0])
)

COMFY_ROOT = _pick_path(["PHOTO_COMFYUI_ROOT", "COMFYUI_ROOT"], CFG, "comfyui_root", [TOOL_HOME / "ComfyUI"], must_exist=False, is_dir=True)
assert COMFY_ROOT is not None
_default_comfy_python = COMFY_ROOT / (".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python")
COMFY_PYTHON = _pick_path(["PHOTO_COMFYUI_PYTHON", "COMFYUI_PYTHON"], CFG, "comfyui_python", [_default_comfy_python], must_exist=True) or _default_comfy_python
COMFY_USER_DIRECTORY = _pick_path(["PHOTO_COMFYUI_USER_DIRECTORY", "COMFYUI_USER_DIRECTORY"], CFG, "comfyui_user_directory", [COMFY_ROOT / "user"], must_exist=False) or (COMFY_ROOT / "user")

_photoshop: Path | None = _pick_path(["PHOTO_PHOTOSHOP", "PHOTOSHOP_EXE"], CFG, "photoshop_exe")
if _photoshop is None and os.name == "nt":
    _photoshop = _find_glob(Path(r"C:\Program Files\Adobe"), "Adobe Photoshop*/Photoshop.exe")
    if _photoshop is None:
        # Handle non-standard install roots on Windows when explicitly configured only; never guess drives.
        _photoshop = None

_lightroom: Path | None = _pick_path(["PHOTO_LIGHTROOM", "LIGHTROOM_EXE"], CFG, "lightroom_exe")
if _lightroom is None and os.name == "nt":
    _lightroom = _find_glob(Path(r"C:\Program Files\Adobe"), "Adobe Lightroom Classic*/Lightroom.exe") or _find_glob(
        Path(r"C:\Program Files\Adobe"), "Adobe Lightroom Classic*/**/Lightroom.exe"
    )

PHOTOSHOP: Path | None = _photoshop
LIGHTROOM: Path | None = _lightroom
PYTHON_EXE: Path = _pick_path(["PHOTO_PYTHON"], CFG, "python_exe", [Path(sys.executable)], must_exist=True) or Path(sys.executable)


def hf_base_url() -> str:
    explicit = os.environ.get("HF_ENDPOINT", "").strip()
    return (explicit or "https://huggingface.co").rstrip("/")


def hf_urls(repo: str, revision: str, filename: str) -> list[str]:
    """Official pinned resolve URL first; public mirror as automatic fallback when official is unreachable."""
    from urllib.parse import quote

    quoted = quote(filename)
    primary_base = hf_base_url()
    urls = [f"{primary_base}/{repo}/resolve/{revision}/{quoted}"]
    official = f"https://huggingface.co/{repo}/resolve/{revision}/{quoted}"
    mirror = f"https://hf-mirror.com/{repo}/resolve/{revision}/{quoted}"
    for extra in (official, mirror):
        if extra not in urls:
            urls.append(extra)
    return urls
