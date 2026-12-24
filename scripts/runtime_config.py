#!/usr/bin/env python3
"""Shared, environment-driven paths for the public photo workflow."""
from __future__ import annotations

import os
import shutil
from pathlib import Path


def _configured_path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, str(default))).expanduser()


def _optional_executable(name: str, executable_names: list[str]) -> Path | None:
    configured = os.environ.get(name)
    if configured:
        return Path(configured).expanduser()
    for executable_name in executable_names:
        found = shutil.which(executable_name)
        if found:
            return Path(found)
    return None


TOOL_HOME = _configured_path("PHOTO_TOOL_HOME", Path.home() / ".photo-grade-retouch")
DARKTABLE = _configured_path(
    "DARKTABLE_CLI",
    Path(shutil.which("darktable-cli") or shutil.which("darktable-cli.exe") or (TOOL_HOME / "darktable" / "bin" / "darktable-cli.exe")),
)
COMFY_ROOT = _configured_path("COMFYUI_ROOT", TOOL_HOME / "ComfyUI")
COMFY_USER_DIRECTORY = _configured_path("COMFYUI_USER_DIRECTORY", COMFY_ROOT / "user")
COMFY_PYTHON = _configured_path("COMFYUI_PYTHON", COMFY_ROOT / ".venv" / "Scripts" / "python.exe")
EXIFTOOL = _configured_path(
    "EXIFTOOL",
    Path(shutil.which("exiftool") or shutil.which("exiftool.exe") or (TOOL_HOME / "exiftool" / "exiftool.exe")),
)
PHOTOSHOP = _optional_executable("PHOTOSHOP_EXE", ["Photoshop.exe", "photoshop"])
LIGHTROOM = _optional_executable("LIGHTROOM_EXE", ["Lightroom.exe", "lightroom"])
