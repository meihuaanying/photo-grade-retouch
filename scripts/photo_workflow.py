#!/usr/bin/env python3
"""Auditable photo grading & retouching workflow (v1 legacy-compatible, v2 strict).

v2 strict guarantees:
1. Sealed machine + visual analysis bound by analysis_digest.
2. Reviewed cleanup masks approved before propose (if any cleanup masks exist).
3. Real online reference research (analysis/reference-research.json) bound by reference_digest.
4. 2-4 genuinely different schemes (CIEDE2000 distinctness on pre-snow graded renders), each with
   valid grade/retouch parameters, non-placeholder design text and reference_ids.
5. Previews rendered from the exact same processing pipeline, cleanup cache and snow logic as finalize,
   covering every representative & scene group, with unified face detail crops and a scheme overview grid.
6. Staging-then-commit propose: failed proposals never overwrite existing proposals, previews or approvals.
7. Approval binds scheme, source & working files, masks, scene labels, analysis, reference research,
   rendered previews (including overview_sha256) and preview delivery attestation.
8. Output folders validated against path traversal and overlap; partial runs never pollute main status.
9. Full EXIF metadata preservation and per-file verification on every output.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path, PureWindowsPath
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from color_engine import (
    analyze_rgb,
    apply_grade,
    comparison,
    create_cube,
    read_rgb,
    save_rgb,
    validate_grade_overrides,
)
from design_workflow import (
    deep_merge,
    require_sealed_analysis,
    retouch_for_record,
    scheme_for_record,
    validate_scheme_design,
)
from io_utils import (
    atomic_save_pil,
    atomic_save_rgb,
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_text,
    resolve_working_source,
    sha256_file,
    sha256_json,
)
from metadata_engine import exiftool_version, find_exiftool, preserve_metadata, run_exiftool
from region_color_engine import (
    REGION_ORDER,
    apply_designed_grade,
    distinctness_report,
    evaluate_color_quality,
    evaluate_grade_change,
    small_render,
)
from retouch_engine import detect_faces, retouch, validate_retouch_overrides
from runtime_config import (
    COMFY_ROOT,
    DARKTABLE,
    EXIFTOOL,
    LIGHTROOM,
    PHOTOSHOP,
    TOOL_HOME,
)
from snow_engine import apply_snow, merged_snow, snow_skip_reason, stable_seed

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".nef", ".nrw", ".raw", ".cr2", ".cr3", ".arw", ".dng", ".raf", ".orf", ".rw2"}
RAW_EXTENSIONS = {".nef", ".nrw", ".raw", ".cr2", ".cr3", ".arw", ".dng", ".raf", ".orf", ".rw2"}
EXCLUDED_PARTS = {"豆包修图输出", ".doubao-photo", "__pycache__", "proposal-previews", "previews", ".git"}
JOB_MARKER_NAME = ".doubao-photo"
PROTECTED_OUTPUT_PARTS = {
    "analysis", "masks", "schemes", "work", "proposal-previews", "previews", "references",
    "detections", ".git", ".github", "models", ".doubao-photo", "__pycache__", ".propose-staging",
}
SCHEME_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
WINDOWS_RESERVED_NAMES = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
CLEAN_PIPELINE_VERSION = "big-lama-fullres-v1+feather1.2"
PIXEL_PIPELINE_VERSION = "shared-retouch-grade-snow-v2"


def read_gray(path: str | Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


def _resolve_mask_path(job_dir: Path, mask_path: str | Path) -> Path:
    candidate = Path(str(mask_path))
    if not candidate.is_absolute():
        candidate = job_dir / candidate
    return candidate.resolve()


def load_scene_map(job_dir: Path) -> dict[str, dict[str, Any]]:
    """Per-photo indoor/outdoor labels from visual review (auto-generated at seal, or legacy file)."""
    for name in ("scene-classification.json", "scene-map.json"):
        path = job_dir / name
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            images = data.get("images", data)
            if not isinstance(images, dict):
                return {}
            result: dict[str, dict[str, Any]] = {}
            for key, value in images.items():
                result[str(key)] = dict(value) if isinstance(value, dict) else {"scene": str(value)}
            return result
    visual_path = job_dir / "analysis" / "visual-analysis.json"
    if visual_path.is_file():
        try:
            from design_workflow import visual_scene_map

            return {rid: {"scene": sc} for rid, sc in visual_scene_map(json.loads(visual_path.read_text(encoding="utf-8"))).items()}
        except Exception:
            return {}
    return {}


def _scene_label(scene_map: dict[str, dict[str, Any]], image_id: str) -> str:
    entry = scene_map.get(image_id) or {}
    value = entry.get("scene", "unknown") if isinstance(entry, dict) else str(entry)
    return str(value or "unknown")


def scene_map_digest(job_dir: Path) -> str | None:
    for name in ("scene-classification.json", "scene-map.json"):
        path = job_dir / name
        if path.is_file():
            return sha256_file(path)
    return None


def compute_base_input_fingerprint(job_dir: Path, job: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    job_dir = job_dir.resolve()
    source = Path(str(record["source"])).resolve()
    working = resolve_working_source(job_dir, record)
    mask_info = None
    if record.get("mask_path"):
        mp = _resolve_mask_path(job_dir, record["mask_path"])
        mask_info = {"path": str(mp), "sha256": sha256_file(mp) if mp.is_file() else "MISSING"}
    scene_map = load_scene_map(job_dir)
    return {
        "source_sha256": sha256_file(source) if source.is_file() else "MISSING",
        "working_source": str(working),
        "working_source_sha256": sha256_file(working) if working.is_file() else "MISSING",
        "mask": mask_info,
        "masks_approved": bool(job.get("masks_approved")),
        "scene": _scene_label(scene_map, record["id"]),
        "scene_map_digest": scene_map_digest(job_dir),
        "scene_group": record.get("scene_group"),
        "pixel_pipeline": PIXEL_PIPELINE_VERSION,
    }


def _validate_scheme_id(value: Any, label: str = "scheme_id") -> str:
    if not isinstance(value, str) or not SCHEME_ID_RE.match(value):
        raise ValueError(f"Invalid {label} {value!r}: use 1-64 chars matching ^[A-Za-z0-9_-]+$ (no paths or special characters)")
    if value.lower() in WINDOWS_RESERVED_NAMES:
        raise ValueError(f"Reserved operating-system name is not allowed for {label}: {value}")
    return value


def validate_output_subdir(job_dir: Path, value: str, label: str = "out_dir") -> str:
    """Validate a relative output subfolder name inside job_dir; reject traversal, absolute paths and internal folders."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty relative folder path inside the job directory")
    raw = value.strip()
    if "\x00" in raw or raw.startswith(("/", "\\")) or ":" in raw:
        raise ValueError(f"{label} must be relative (no drive letters, colons, leading slashes or UNC paths): {value!r}")
    if Path(raw).is_absolute() or PureWindowsPath(raw).is_absolute():
        raise ValueError(f"{label} must be a relative path: {value!r}")
    norm = raw.replace("\\", "/")
    parts = norm.split("/")
    clean_parts = []
    for part in parts:
        part = part.strip()
        if not part or part in {".", ".."} or part.startswith(".."):
            raise ValueError(f"{label} contains unsafe path segment {part!r}: {value!r}")
        if any(ch in part for ch in '*?"<>|'):
            raise ValueError(f"{label} contains illegal filename characters: {part!r}")
        clean_parts.append(part)
    if not clean_parts:
        raise ValueError(f"{label} cannot be empty or point to the job root itself")
    first_lower = clean_parts[0].lower()
    if clean_parts[0] in PROTECTED_OUTPUT_PARTS or first_lower in {p.lower() for p in PROTECTED_OUTPUT_PARTS}:
        raise ValueError(f"{label} cannot write into internal/protected folder {clean_parts[0]!r}: {sorted(PROTECTED_OUTPUT_PARTS)}")
    job_root = Path(job_dir).resolve()
    resolved = (job_root / Path(*clean_parts)).resolve()
    if resolved == job_root or job_root not in resolved.parents:
        raise ValueError(f"{label} must resolve strictly inside the job directory: {resolved}")
    if (resolved / JOB_MARKER_NAME).is_file() and clean_parts != ["final"]:
        raise ValueError(f"{label} points to another job directory (has {JOB_MARKER_NAME}): {clean_parts}")
    return "/".join(clean_parts)


def _validate_output_pair(job_dir: Path, out_dir: str, snow_out_dir: str | None) -> tuple[str, str | None]:
    out_norm = validate_output_subdir(job_dir, out_dir, "out_dir")
    if snow_out_dir is None:
        return out_norm, None
    snow_norm = validate_output_subdir(job_dir, snow_out_dir, "snow_out_dir")
    a = Path(out_norm)
    b = Path(snow_norm)
    if a == b or a in b.parents or b in a.parents:
        raise ValueError(f"out_dir ({out_norm}) and snow_out_dir ({snow_norm}) must be distinct and non-overlapping folders")
    return out_norm, snow_norm


def load_job(path: str | Path) -> tuple[Path, dict[str, Any]]:
    job_dir = Path(path).resolve()
    job = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
    return job_dir, job


def save_job(job_dir: Path, job: dict[str, Any]) -> None:
    atomic_write_json(Path(job_dir) / "job.json", job)


def approval_payload(job_dir: Path, job: dict[str, Any], scheme: dict[str, Any]) -> dict[str, Any]:
    job_dir = Path(job_dir).resolve()
    masks = []
    for r in job["images"]:
        if r.get("mask_path"):
            mp = _resolve_mask_path(job_dir, r["mask_path"])
            masks.append({"id": r["id"], "path": str(mp), "sha256": sha256_file(mp) if mp.is_file() else "MISSING"})
    sources = [{"id": r["id"], "sha256": sha256_file(r["source"]) if Path(r["source"]).is_file() else "MISSING"} for r in job["images"]]
    working_sources = []
    for r in job["images"]:
        if r.get("status") in {"ready", "done", "final_error"}:
            ws = resolve_working_source(job_dir, r)
            working_sources.append({"id": r["id"], "path": str(ws), "sha256": sha256_file(ws) if ws.is_file() else "MISSING"})
    payload: dict[str, Any] = {
        "scheme_digest": sha256_json(scheme),
        "masks": masks,
        "sources": sources,
        "working_sources": working_sources,
        "masks_confirmation": job.get("masks_confirmation"),
    }
    if int(job.get("version", 1)) >= 2:
        ref_file = job_dir / "analysis" / "reference-research.json"
        prop_file = job_dir / "proposals.json"
        manifest_file = job_dir / "preview-manifest.json"
        overview_file = job_dir / "方案总览.jpg"
        delivery = job.get("preview_delivery") or {}
        proposals_digest = None
        if prop_file.is_file():
            try:
                proposals_digest = sha256_json(json.loads(prop_file.read_text(encoding="utf-8")))
            except json.JSONDecodeError:
                proposals_digest = "INVALID_JSON"
        payload.update({
            "analysis_digest": job.get("analysis_digest"),
            "reference_digest": sha256_file(ref_file) if ref_file.is_file() else None,
            "proposal_digest": proposals_digest,
            "proposal_run_id": job.get("proposal_run_id"),
            "preview_delivery_digest": sha256_file(manifest_file) if manifest_file.is_file() else None,
            "preview_delivery_record": {
                "manifest_digest": delivery.get("manifest_digest"),
                "proposal_digest": delivery.get("proposal_digest"),
                "reference_digest": delivery.get("reference_digest"),
            } if delivery else None,
            "overview_sha256": sha256_file(overview_file) if overview_file.is_file() else None,
            "scene_map_digest": scene_map_digest(job_dir),
            "snow_variant_scheme_id": job.get("snow_variant_scheme_id"),
            "snow_variant_scheme_digest": job.get("snow_variant_scheme_digest"),
            "pixel_pipeline": PIXEL_PIPELINE_VERSION,
        })
    return payload


def http_json(url: str, timeout: int = 5) -> Any:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=timeout) as response:
        return json.load(response)


def decode_raw(source: Path, output: Path, max_side: int | None = None) -> None:
    if not DARKTABLE.exists():
        raise RuntimeError(f"darktable-cli not found: {DARKTABLE}. Set PHOTO_DARKTABLE or configure tools config.json.")
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(DARKTABLE), str(source), str(output),
        "--hq", "true", "--apply-custom-presets", "false",
        "--out-ext", output.suffix.lstrip("."),
        "--core", "--disable-opencl",
        "--conf", "plugins/imageio/format/jpeg/quality=94",
    ]
    if max_side:
        command.extend(["--width", str(max_side), "--height", str(max_side)])
    subprocess.run(command, check=True, timeout=300, capture_output=True, text=True)
    if not output.exists():
        raise RuntimeError(f"darktable did not create {output}")


def grade_for_record(scheme: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    """Resolve scene/image overrides and bounded global or subject-based exposure."""
    import copy
    effective = scheme_for_record(scheme, record)
    raw_grade = effective.get("grade") or {}
    validate_grade_overrides(raw_grade, allow_designed=True)
    grade = copy.deepcopy(raw_grade)
    auto = effective.get("auto_exposure") or {}
    if auto and str(auto.get("mode", "global")) == "subject":
        grade["_subject_exposure"] = auto
        return grade
    if auto:
        median = float(record.get("metrics", {}).get("luminance", {}).get("50", 0))
        target = float(auto.get("target_median", 0.45) or 0)
        if median > 0.01 and target > 0:
            strength = float(auto.get("strength", 0.75))
            minimum = float(auto.get("min", -0.35))
            maximum = float(auto.get("max", 1.1))
            offset = float(np.clip(math.log2(target / median) * strength, minimum, maximum))
            grade["exposure"] = float(np.clip(float(grade.get("exposure", 0) or 0) + offset, -3.0, 3.0))
    return grade


def doctor() -> dict[str, Any]:
    packages = {}
    for name in ["numpy", "opencv-python-headless", "pillow", "tifffile", "mediapipe", "transformers", "torch", "rawpy", "requests"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    result: dict[str, Any] = {
        "python": sys.version,
        "executable": sys.executable,
        "packages": packages,
        "darktable_cli": {"path": str(DARKTABLE), "ready": Path(DARKTABLE).is_file()},
        "photoshop": {"path": str(PHOTOSHOP) if PHOTOSHOP else None, "ready": bool(PHOTOSHOP and Path(PHOTOSHOP).is_file())},
        "lightroom": {"path": str(LIGHTROOM) if LIGHTROOM else None, "ready": bool(LIGHTROOM and Path(LIGHTROOM).is_file())},
        "lama_backend": "standalone_big_lama_jit",
        "tool_home": str(TOOL_HOME),
        "comfy_root": str(COMFY_ROOT) if COMFY_ROOT else None,
    }
    try:
        result["exiftool"] = {"ready": True, "path": str(find_exiftool()), "version": exiftool_version()}
    except Exception as exc:
        result["exiftool"] = {"ready": False, "error": str(exc)}
    try:
        from prepare_models import verify_local_models
        verified = verify_local_models()
        result["models"] = {key: {"ready": bool(ok), "sha256_verified": bool(ok)} for key, ok in verified.items()}
    except Exception as exc:
        result["models"] = {"error": str(exc)}
    try:
        import torch
        result["gpu"] = {"cuda": torch.cuda.is_available(), "name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    except Exception as exc:
        result["gpu"] = {"ready": False, "error": str(exc)}
    try:
        stats = http_json("http://127.0.0.1:8188/system_stats", 2)
        result["comfyui"] = {"ready": True, "version": stats["system"]["comfyui_version"]}
    except Exception:
        result["comfyui"] = {"ready": False, "hint": "Optional ComfyUI local server not running (only needed for generative background fill)"}
    return result


def _looks_like_job_dir(path: Path) -> bool:
    if (path / JOB_MARKER_NAME).is_file():
        return True
    job_json = path / "job.json"
    if job_json.is_file():
        try:
            data = json.loads(job_json.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("images"), list):
                return True
        except (OSError, json.JSONDecodeError):
            return True
    return False


def scan(input_dir: Path, job_dir: Path, workflow_version: int = 2, self_test: bool = False) -> dict[str, Any]:
    input_dir = input_dir.resolve()
    job_dir = job_dir.resolve()
    if not input_dir.is_dir():
        raise ValueError(f"Input folder does not exist: {input_dir}")
    if input_dir == job_dir or job_dir in input_dir.parents:
        raise ValueError("Job output directory must not equal or contain the source input folder")

    job_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(job_dir / JOB_MARKER_NAME, "Photo Grade Retouch job directory (never scanned as source photos)\n")

    files: list[Path] = []
    for path in sorted(input_dir.rglob("*"), key=lambda p: str(p).lower()):
        rel_parts = path.relative_to(input_dir).parts
        if path == job_dir or job_dir in path.parents:
            continue
        if any(part in EXCLUDED_PARTS for part in rel_parts):
            continue
        if any(part.startswith(".") for part in rel_parts):
            continue
        if path.is_dir():
            if _looks_like_job_dir(path):
                continue
            continue
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if path.name.startswith("~$") or path.stem.endswith("-before-after"):
            continue
        # Skip files inside any nested job directory
        if any(_looks_like_job_dir(parent) for parent in path.parents if parent != input_dir and parent.is_relative_to(input_dir)):
            continue
        files.append(path.resolve())

    if not files:
        raise ValueError(f"No supported photo files found in {input_dir} (excluded internal output folders)")

    rep_indices = set(sorted(set([0, len(files) // 2, len(files) - 1])))
    records: list[dict[str, Any]] = []
    for index, source in enumerate(files):
        image_id = f"img_{index + 1:04d}"
        base_rel = (Path("work") / "base" / f"{image_id}.tif").as_posix()
        record: dict[str, Any] = {
            "id": image_id,
            "source": str(source),
            "relative_path": source.relative_to(input_dir).as_posix(),
            "sha256": sha256_file(source),
            "bytes": source.stat().st_size,
            "representative": index in rep_indices,
            "status": "ready",
            "scene_group": None,
        }
        try:
            if source.suffix.lower() in RAW_EXTENSIONS:
                print(json.dumps({"decoding_raw": str(source), "progress": f"{index + 1}/{len(files)}"}, ensure_ascii=False), flush=True)
                base_path = job_dir / base_rel
                decode_raw(source, base_path)
                record["working_source"] = base_rel
            else:
                record["working_source"] = str(source)
            working = resolve_working_source(job_dir, record)
            rgb_small, _ = read_rgb(working, max_side=1600)
            atomic_save_pil(Image.fromarray(np.round(np.clip(rgb_small, 0, 1) * 255).astype(np.uint8)), job_dir / "previews" / f"{image_id}.jpg", quality=90)
            record["metrics"] = analyze_rgb(rgb_small)
        except Exception as exc:
            record["status"] = "error"
            record["error"] = f"{type(exc).__name__}: {exc}"
            print(json.dumps({"scan_error": str(source), "error": record["error"]}, ensure_ascii=False), flush=True)
        records.append(record)
        if record["status"] == "ready":
            print(json.dumps({"scanned": record["relative_path"], "id": image_id}, ensure_ascii=False), flush=True)

    job = {
        "version": int(workflow_version),
        "self_test": bool(self_test),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input_dir": str(input_dir),
        "status": "scanned",
        "approved": False,
        "approval_token": None,
        "masks_approved": False,
        "analysis_status": "not_started",
        "images": records,
        "tool_home": str(TOOL_HOME),
    }
    save_job(job_dir, job)
    return job


# ---------------------------------------------------------------------------
# Shared pixel pipeline (single source of truth for propose previews & finalize)
# ---------------------------------------------------------------------------

def _cleaned_working_image(job_dir: Path, record: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    """Return the cleanup-resolved working file path.

    If a cleanup mask exists, run Big-LaMa at full resolution ONCE keyed by content hashes and
    cache as 16-bit TIFF. Both propose previews and finalize read this exact cached TIFF, so
    preview and batch cleanup pixels are identical by construction.
    """
    working = resolve_working_source(job_dir, record)
    if not working.is_file():
        raise FileNotFoundError(f"Working source image missing: {working}")
    working_sha = sha256_file(working)
    if not record.get("mask_path"):
        return working, {"cleanup_applied": False, "working_source_sha256": working_sha, "cache_key": None}
    mask_path = _resolve_mask_path(job_dir, record["mask_path"])
    if not mask_path.is_file():
        raise FileNotFoundError(f"Cleanup mask missing for {record['id']}: {mask_path}")
    mask_sha = sha256_file(mask_path)
    key = sha256_json({
        "working_sha256": working_sha,
        "mask_sha256": mask_sha,
        "clean_version": CLEAN_PIPELINE_VERSION,
    })[:32]
    cache_path = job_dir / "work" / "cleaned_cache" / f"{key}.tif"
    if not cache_path.is_file():
        full_rgb, _ = read_rgb(working)
        mask_arr = read_gray(mask_path)
        if mask_arr.shape != full_rgb.shape[:2]:
            mask_arr = cv2.resize(mask_arr, (full_rgb.shape[1], full_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        from lama_engine import inpaint

        cleaned = inpaint(full_rgb, mask_arr)
        atomic_save_rgb(cache_path, cleaned)
    return cache_path, {
        "cleanup_applied": True,
        "working_source_sha256": working_sha,
        "mask_sha256": mask_sha,
        "cache_key": key,
        "cache_sha256": sha256_file(cache_path),
        "cache_file": str(cache_path),
    }


def load_reviewed_region_masks(job_dir: Path, record: dict[str, Any], target_shape: tuple[int, int]) -> dict[str, np.ndarray]:
    folder = job_dir / "region-masks" / str(record["id"])
    if not folder.is_dir():
        return {}
    masks: dict[str, np.ndarray] = {}
    th, tw = int(target_shape[0]), int(target_shape[1])
    for name in REGION_ORDER:
        candidate = folder / f"{name}.png"
        if candidate.is_file():
            arr = np.asarray(Image.open(candidate).convert("L"), dtype=np.float32) / 255.0
            if arr.shape != (th, tw):
                arr = cv2.resize(arr, (tw, th), interpolation=cv2.INTER_NEAREST)
            masks[name] = np.clip(arr, 0.0, 1.0)
    return masks


def _safe_face_boxes(rgb: np.ndarray) -> list[list[float]]:
    try:
        faces = detect_faces(rgb)
        from retouch_engine import _face_box

        return [[round(v, 1) for v in _face_box(p)] for p in faces]
    except Exception:
        return []


def _apply_snow_stage(
    graded: np.ndarray,
    effective_snow: dict[str, Any] | None,
    scene: str,
    image_id: str,
    face_boxes: list[list[float]],
) -> tuple[np.ndarray, dict[str, Any]]:
    if not effective_snow:
        return graded.copy(), {"enabled": False, "scene": scene}
    if not effective_snow.get("enabled", True):
        return graded.copy(), {"enabled": False, "skipped": True, "reason": "snow_disabled", "scene": scene}
    skip_reason = snow_skip_reason(effective_snow, scene)
    if skip_reason:
        return graded.copy(), {"enabled": False, "skipped": True, "reason": skip_reason, "scene": scene}
    boxes = face_boxes
    if not boxes and float(effective_snow.get("face_protect", 0.85) or 0) > 0:
        boxes = _safe_face_boxes(graded)
    out, report = apply_snow(graded, effective_snow, seed=stable_seed(image_id), face_boxes=boxes)
    report["scene"] = scene
    report["skipped"] = False
    return out, report


def _process_pixels(
    job_dir: Path,
    job: dict[str, Any],
    scheme: dict[str, Any],
    record: dict[str, Any],
    max_side: int | None = 1800,
    snow_scheme_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The ONE pipeline used by propose previews and finalize.

    Order: cleanup (cached full-res Big-LaMa 16-bit TIFF) -> retouch -> grade (+region masks)
    -> quality/change gates -> snow (scene-aware skip + current face boxes).
    """
    strict = int(job.get("version", 1)) >= 2
    working = resolve_working_source(job_dir, record)
    original, meta = read_rgb(working, max_side=max_side)
    cleaned_path, cleanup_report = _cleaned_working_image(job_dir, record)
    base_rgb, _ = read_rgb(cleaned_path, max_side=max_side)
    cleanup_report["working_source"] = str(working)

    retouch_cfg = retouch_for_record(scheme, record, strict_v2=strict)
    if retouch_cfg:
        after_retouch, retouch_report = retouch(base_rgb, retouch_cfg)
        if strict and str(retouch_cfg.get("engine", "professional")) in {"professional", "pro", "professional-natural"}:
            gate = (retouch_report or {}).get("quality_gate") or {}
            if gate and not gate.get("pass", True):
                raise RuntimeError(f"Professional retouch quality gate failed on {record['id']}: {gate}")
    else:
        after_retouch = base_rgb.copy()
        retouch_report = {}

    pre_grade = after_retouch.copy()
    applied_grade = grade_for_record(scheme, record)
    scene_map = load_scene_map(job_dir)
    scene = _scene_label(scene_map, record["id"])
    face_boxes = (retouch_report or {}).get("face_boxes") or []

    if strict:
        region_masks = load_reviewed_region_masks(job_dir, record, pre_grade.shape[:2])
        semantic = str(retouch_cfg.get("semantic", "auto")) if retouch_cfg else "auto"
        graded, color_report = apply_designed_grade(pre_grade, applied_grade, semantic=semantic, region_masks=region_masks or None)
        effective_scheme = scheme_for_record(scheme, record)
        quality_gate = evaluate_color_quality(pre_grade, graded, effective_scheme.get("color_quality"))
        grade_change = evaluate_grade_change(pre_grade, graded)
        color_report["quality_gate"] = quality_gate
        color_report["grade_change"] = grade_change
        if not quality_gate.get("pass", False):
            failed_checks = [k for k, ok in (quality_gate.get("checks") or {}).items() if not ok]
            th = quality_gate.get("thresholds") or {}
            raise RuntimeError(
                f"Colour quality gate failed on {record['id']} for scheme {scheme['id']}: "
                f"failed_checks={failed_checks}, "
                f"highlight_clip_increase_pct={quality_gate.get('highlight_clip_increase_pct')} (limit {th.get('max_highlight_clip_increase')}), "
                f"shadow_clip_increase_pct={quality_gate.get('shadow_clip_increase_pct')} (limit {th.get('max_shadow_clip_increase')}), "
                f"saturation_drop_ratio={quality_gate.get('saturation_drop_ratio')} (limit {th.get('max_saturation_drop_ratio')})"
            )
        if not grade_change.get("pass", False):
            raise RuntimeError(
                f"Scheme {scheme['id']} produced negligible colour/tonal change on {record['id']} "
                f"(mean delta E00={grade_change.get('mean_delta_e00')}, required >= {grade_change.get('min_required_delta_e00')}); "
                "grade must be a real designed adjustment, not empty or grain-only"
            )
    else:
        graded = apply_grade(pre_grade, applied_grade)
        color_report = {"mode": "global_lut_or_sliders", "applied_grade": applied_grade}

    snow_source = snow_scheme_override if snow_scheme_override is not None else scheme
    effective_snow = scheme_for_record(snow_source, record).get("snow")
    final_rgb, snow_report = _apply_snow_stage(graded, effective_snow, scene, record["id"], face_boxes)

    return {
        "original": original,
        "result": final_rgb,
        "graded": graded,
        "retouch_report": retouch_report or {},
        "retouch_applied": bool(retouch_cfg and float(np.mean(np.abs(after_retouch.astype(np.float32) - base_rgb.astype(np.float32)))) > 1e-4),
        "color_report": color_report,
        "snow_report": snow_report,
        "scene": scene,
        "applied_grade": applied_grade,
        "cleanup_report": cleanup_report,
        "face_boxes": face_boxes,
        "source_metadata": meta,
    }


# ---------------------------------------------------------------------------
# Proposal rendering, overview board, face detail sheets and manifest checks
# ---------------------------------------------------------------------------

def _cjk_font(size: int) -> tuple[Any, bool]:
    for path in (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ):
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size), True
            except OSError:
                pass
    return ImageFont.load_default(), False


def _unified_face_crop_box(image_id: str, rgb: np.ndarray, face_boxes: list[list[float]] | None = None, cache: dict[str, tuple[int, int, int, int]] | None = None) -> tuple[int, int, int, int] | None:
    if cache is not None and image_id in cache:
        return cache[image_id]
    boxes = list(face_boxes or [])
    if not boxes:
        boxes = _safe_face_boxes(rgb)
    result = None
    if boxes:
        box = max(boxes, key=lambda b: max(1.0, float(b[2]) - float(b[0])) * max(1.0, float(b[3]) - float(b[1])))
        x1, y1, x2, y2 = [float(v) for v in box[:4]]
        h, w = rgb.shape[:2]
        fw, fh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        left = max(0, round(x1 - fw * 0.55))
        top = max(0, round(y1 - fh * 0.65))
        right = min(w, round(x2 + fw * 0.55))
        bottom = min(h, round(y2 + fh * 0.75))
        if right - left >= 24 and bottom - top >= 24:
            result = (left, top, right, bottom)
    if cache is not None:
        if result is not None:
            cache[image_id] = result
    return result


def _to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.round(np.clip(arr, 0, 1) * 255).astype(np.uint8), "RGB")


def _fit_text(draw: Any, text: str, font: Any, max_width: int) -> str:
    """Truncate a label with an ellipsis so it never overflows into a neighbouring column."""
    if max_width <= 0:
        return ""
    text = str(text or "")
    if draw.textlength(text, font=font) <= max_width:
        return text
    ellipsis = "…"
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if draw.textlength(text[:mid] + ellipsis, font=font) <= max_width:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo] + ellipsis


def _build_overview_board(
    dest: Path,
    schemes: list[dict[str, Any]],
    representatives: list[dict[str, Any]],
    original_imgs: dict[str, np.ndarray],
    result_imgs: dict[tuple[str, str], np.ndarray],
    cell_info: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> None:
    """Grid overview: rows = representative images (all scene groups), columns = Original + schemes.

    Per-cell captions report the ACTUAL effects applied on that image (cleanup / retouch / grade /
    snow applied vs scene-skipped) and are pixel-width-fitted so columns never overlap.
    """
    font, cjk = _cjk_font(22)
    small_font, _ = _cjk_font(18)
    tiny_font, _ = _cjk_font(16)
    margin = 20
    header_h = 76
    row_label_w = 180
    cell_info = cell_info or {}
    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    max_title_w = 0
    for s in schemes:
        t = str(s.get("name") or s["id"]) if cjk else s["id"]
        max_title_w = max(max_title_w, int(probe.textlength(t, font=font)))
    cell_w = max(450, min(760, max_title_w + 36))
    cell_h = 336
    ncols = len(schemes) + 1
    board_w = margin * 2 + row_label_w + ncols * cell_w
    board_h = margin + header_h + len(representatives) * (cell_h + 10) + margin
    canvas = Image.new("RGB", (board_w, board_h), "#17191D")
    draw = ImageDraw.Draw(canvas)

    titles = [("原图 Before" if cjk else "Original")] + [
        f"{s['name']}" if cjk else s["id"] for s in schemes
    ]
    for col, text in enumerate(titles):
        x = margin + row_label_w + col * cell_w + 10
        clean = text if cjk or col == 0 else schemes[col - 1]["id"]
        draw.text((x, margin + 22), _fit_text(draw, clean, font, cell_w - 24), font=font, fill="#F2F4F8")

    for row_idx, record in enumerate(representatives):
        rid = record["id"]
        y = margin + header_h + row_idx * (cell_h + 10)
        label = f"{rid}\n{record.get('scene_group') or ''}"
        draw.multiline_text((margin + 4, y + 16), _fit_text(draw, label.split("\n")[0], small_font, row_label_w - 12) + "\n" + _fit_text(draw, str(record.get('scene_group') or ''), small_font, row_label_w - 12), font=small_font, fill="#C8CEDA", spacing=6)
        cells = [original_imgs[rid]] + [result_imgs[(s["id"], rid)] for s in schemes]
        for col, arr in enumerate(cells):
            im = _to_pil(arr)
            im.thumbnail((cell_w - 12, cell_h - 62), Image.Resampling.LANCZOS)
            tile = Image.new("RGB", (cell_w - 8, cell_h - 56), "#0F1115")
            tile.paste(im, ((tile.width - im.width) // 2, (tile.height - im.height) // 2))
            canvas.paste(tile, (margin + row_label_w + col * cell_w + 4, y + 52))
            if col == 0:
                cap1 = "原图 Before" if cjk else "Before"
                cap2 = ""
            else:
                s = schemes[col - 1]
                sid = s["id"]
                info = cell_info.get((sid, rid), {})
                stages = []
                if info.get("cleanup"):
                    stages.append("清理" if cjk else "cleanup")
                if info.get("retouch"):
                    stages.append("精修" if cjk else "retouch")
                stages.append("调色" if cjk else "grade")
                cap1 = f"{sid} · " + "+".join(stages) if cjk else f"{sid} ({'+'.join(stages)})"
                if info.get("snow"):
                    cap2 = "雪花：本张已添加（效果示意）" if cjk else "snow: applied"
                elif info.get("snow_skipped"):
                    cap2 = f"雪花：跳过（{info.get('snow_reason') or 'scene'}）" if cjk else f"snow: skipped ({info.get('snow_reason') or 'scene'})"
                else:
                    cap2 = "雪花：无" if cjk else "snow: none"
            cap_color = "#9FD3FF" if col > 0 else "#D7DCE5"
            draw.text((margin + row_label_w + col * cell_w + 8, y + 3), _fit_text(draw, cap1, small_font, cell_w - 18), font=small_font, fill=cap_color)
            if cap2:
                draw.text((margin + row_label_w + col * cell_w + 8, y + 26), _fit_text(draw, cap2, tiny_font, cell_w - 18), font=tiny_font, fill="#B8C0CE")

    dest.parent.mkdir(parents=True, exist_ok=True)
    atomic_save_pil(canvas, dest, quality=92)


def _build_face_overview(
    dest: Path,
    image_id: str,
    schemes: list[dict[str, Any]],
    original_crop: np.ndarray,
    result_crops: dict[str, np.ndarray],
) -> None:
    font, cjk = _cjk_font(22)
    n = len(schemes) + 1
    tile_h = 520
    gap = 12
    tiles = []
    labels = [("原图" if cjk else "Original")] + [
        (f"{s['name']} ({s['id']})" if cjk else s["id"]) for s in schemes
    ]
    max_w = 0
    prepared = []
    for label, arr in zip(labels, [original_crop] + [result_crops[s["id"]] for s in schemes]):
        im = _to_pil(arr)
        scale = tile_h / max(1, im.height)
        im = im.resize((max(1, round(im.width * scale)), tile_h), Image.Resampling.LANCZOS)
        max_w = max(max_w, im.width)
        prepared.append((label, im))
    # Recompute column width to accommodate the widest label without overlap
    draw_probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    label_w = max([max_w] + [int(draw_probe.textlength(lbl, font=font)) + 24 for lbl, _ in prepared])
    width = n * label_w + (n + 1) * gap
    canvas = Image.new("RGB", (width, tile_h + 86), "#17191D")
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 12), f"{image_id} 面部/五官统一局部对比（同一裁剪框）" if cjk else f"{image_id} unified face detail comparison", font=font, fill="#F2F4F8")
    for idx, (label, im) in enumerate(prepared):
        x = gap + idx * (label_w + gap)
        draw.text((x + 6, 50), label, font=font, fill="#9FD3FF" if idx else "#E6E9EF")
        canvas.paste(im, (x + (label_w - im.width) // 2, 78))
    atomic_save_pil(canvas, dest, quality=93)


def _readable_image_under(root: Path, relative: str) -> dict[str, Any]:
    if not relative or Path(relative).is_absolute():
        raise RuntimeError("Reference effect image paths must be relative to the job")
    root = root.resolve()
    path = (root / relative).resolve()
    if root not in path.parents or not path.is_file():
        raise RuntimeError(f"Reference effect image is missing or outside the job: {relative}")
    try:
        with Image.open(path) as image:
            image.load()
            width, height = image.size
    except Exception as exc:
        raise RuntimeError(f"Reference effect image is not readable: {relative}") from exc
    if width < 32 or height < 32:
        raise RuntimeError(f"Reference effect image is too small: {relative}")
    return {"path": relative, "sha256": sha256_file(path), "width": width, "height": height}


def _readable_image(job_dir: Path, relative: str) -> dict[str, Any]:
    return _readable_image_under(Path(job_dir).resolve(), relative)


def make_proposal_board(job_dir: Path, proposals: list[dict[str, Any]]) -> Path:
    """Legacy-compatible overview builder from stored comparisons (also used externally)."""
    panels = []
    font, _ = _cjk_font(25)
    for proposal in proposals:
        if not proposal["comparisons"]:
            continue
        with Image.open(job_dir / proposal["comparisons"][0]) as src_im:
            im = src_im.convert("RGB")
        im.thumbnail((1500, 760), Image.Resampling.LANCZOS)
        panel = Image.new("RGB", (1500, im.height + 62), "#17191D")
        panel.paste(im, ((1500 - im.width) // 2, 62))
        draw = ImageDraw.Draw(panel)
        draw.text((18, 15), f"{proposal['id']}  {proposal['name']}", font=font, fill="#F1F3F6")
        panels.append(panel)
    if len(panels) != len(proposals):
        raise RuntimeError("Every scheme needs at least one rendered reference effect image")
    board = Path(job_dir) / "方案总览.jpg"
    canvas = Image.new("RGB", (1500, sum(p.height for p in panels)), "#17191D")
    y = 0
    for panel in panels:
        canvas.paste(panel, (0, y))
        y += panel.height
    atomic_save_pil(canvas, board, quality=92)
    return board


def validate_preview_manifest(job_dir: Path, job: dict[str, Any], scheme_id: str | None = None) -> str:
    """Verify real, readable before/after images for every scheme and scene group plus input bindings."""
    job_dir = Path(job_dir).resolve()
    strict = int(job.get("version", 1)) >= 2
    manifest_path = job_dir / "preview-manifest.json"
    proposals_path = job_dir / "proposals.json"
    if not manifest_path.is_file() or not proposals_path.is_file():
        raise RuntimeError("Reference effect previews have not been generated; run propose first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    proposals = json.loads(proposals_path.read_text(encoding="utf-8"))
    if manifest.get("analysis_digest") != job.get("analysis_digest") or manifest.get("proposal_digest") != sha256_json(proposals):
        raise RuntimeError("Reference effect previews do not match the current analysis and proposals")

    if strict:
        ref_file = job_dir / "analysis" / "reference-research.json"
        current_ref_digest = sha256_file(ref_file) if ref_file.is_file() else None
        if not manifest.get("reference_digest") or manifest.get("reference_digest") != current_ref_digest:
            raise RuntimeError("Reference research (analysis/reference-research.json) changed after proposal previews were rendered; re-run propose")
        if manifest.get("proposal_run_id") != job.get("proposal_run_id"):
            raise RuntimeError("Proposal run id mismatch: previews belong to a different proposal run")
        if manifest.get("fixture_references") and job.get("self_test") is not True:
            raise RuntimeError("Fixture-reference previews are test-only and rejected on non-self-test jobs")

    expected_representatives = {
        r["id"]: r.get("scene_group") for r in job["images"]
        if r.get("representative") and r.get("status") in {"ready", "done", "final_error"}
    }
    expected_groups = {g for g in expected_representatives.values() if g is not None}
    proposal_by_id = {item.get("id"): item for item in proposals.get("schemes", [])}
    selected = [item for item in manifest.get("schemes", []) if scheme_id is None or item.get("id") == scheme_id]
    if not selected or (scheme_id is None and len(selected) != len(proposal_by_id)):
        raise RuntimeError("Reference effect previews do not cover every scheme")
    for scheme_preview in selected:
        current_id = scheme_preview.get("id")
        if current_id not in proposal_by_id:
            raise RuntimeError(f"Reference effect previews reference an unknown scheme: {current_id}")
        scheme_path = job_dir / "schemes" / f"{current_id}.json"
        if not scheme_path.is_file() or scheme_preview.get("scheme_digest") != sha256_json(json.loads(scheme_path.read_text(encoding="utf-8"))):
            raise RuntimeError(f"Scheme changed after its reference effect images were rendered: {current_id}")
        items = scheme_preview.get("items") or []
        by_id = {item.get("image_id"): item for item in items}
        if set(by_id) != set(expected_representatives) or len(by_id) != len(items):
            raise RuntimeError(f"Scheme {current_id} must provide a reference effect image for every representative")
        if expected_groups and {item.get("scene_group") for item in items} != expected_groups:
            raise RuntimeError(f"Scheme {current_id} must provide reference effect images for every scene group")
        for image_id, item in by_id.items():
            if item.get("scene_group") != expected_representatives[image_id]:
                raise RuntimeError(f"Reference effect image has the wrong scene group: {current_id}/{image_id}")
            actual = _readable_image(job_dir, str(item.get("effect_image", "")))
            if item.get("sha256") != actual["sha256"]:
                raise RuntimeError(f"Reference effect image changed after rendering: {current_id}/{image_id}")
            for detail in item.get("detail_images") or []:
                detail_actual = _readable_image(job_dir, str(detail.get("path", "")))
                if detail.get("sha256") != detail_actual["sha256"]:
                    raise RuntimeError(f"Portrait detail preview changed after rendering: {current_id}/{image_id}")
            shared = item.get("shared_detail_overview")
            if shared:
                shared_actual = _readable_image(job_dir, str(shared))
                expected_shared_sha = (manifest.get("shared_detail_overviews") or {}).get(str(shared))
                if expected_shared_sha and shared_actual["sha256"] != expected_shared_sha:
                    raise RuntimeError(f"Shared face detail overview changed after rendering: {shared}")

    overview_actual = _readable_image(job_dir, "方案总览.jpg")
    if manifest.get("overview_sha256") and manifest["overview_sha256"] != overview_actual["sha256"]:
        raise RuntimeError("方案总览.jpg changed after previews were generated; re-run propose")

    if strict:
        current_base = {
            r["id"]: compute_base_input_fingerprint(job_dir, job, r)
            for r in job["images"] if r.get("status") in {"ready", "done", "final_error"}
        }
        stored_base = manifest.get("base_inputs") or {}
        if set(stored_base) != set(current_base):
            raise RuntimeError("Image set changed after proposal previews were rendered; re-run propose")
        for rid, fp in current_base.items():
            if stored_base[rid] != fp:
                raise RuntimeError(f"Preview inputs (source, working image, cleanup mask or scene labels) changed after rendering for {rid}; re-run propose")
    return sha256_file(manifest_path)


def confirm_previews_delivered(job_dir: Path, confirmation: str) -> dict[str, Any]:
    """Record that the agent actually delivered the rendered effect images to the user."""
    job_dir, job = load_job(job_dir)
    if int(job.get("version", 1)) < 2:
        raise RuntimeError("Preview delivery attestation is required for v2 workflows")
    if job.get("status") != "awaiting_selection":
        raise RuntimeError(f"Job is not awaiting preview delivery: {job.get('status')}")
    if not confirmation or not confirmation.strip():
        raise ValueError("A delivery attestation is required after sending the actual effect images")
    manifest_digest = validate_preview_manifest(job_dir, job)
    manifest = json.loads((job_dir / "preview-manifest.json").read_text(encoding="utf-8"))
    proposals_obj = json.loads((job_dir / "proposals.json").read_text(encoding="utf-8"))
    job["preview_delivery"] = {
        "manifest_digest": manifest_digest,
        "proposal_digest": sha256_json(proposals_obj),
        "reference_digest": manifest.get("reference_digest"),
        "proposal_run_id": manifest.get("proposal_run_id"),
        "confirmation": confirmation.strip(),
        "delivered_at": datetime.now().isoformat(timespec="seconds"),
    }
    save_job(job_dir, job)
    return {"status": "previews_delivered", "manifest_digest": manifest_digest}


def propose(job_dir: Path, schemes_path: Path, fixture_references: bool = False) -> dict[str, Any]:
    from reference_research import validate_reference_research, validate_reference_scene_coverage

    job_dir, job = load_job(job_dir)
    strict = int(job.get("version", 1)) >= 2
    analysis = require_sealed_analysis(job_dir, job)

    raw = json.loads(Path(schemes_path).read_text(encoding="utf-8"))
    schemes = raw["schemes"] if isinstance(raw, dict) else raw
    if not isinstance(schemes, list) or not schemes:
        raise ValueError("schemes file must contain a non-empty schemes list")
    if strict and not (2 <= len(schemes) <= 4):
        raise ValueError(f"Strict workflow v2 requires 2 to 4 genuinely different schemes (recommended 2-3); got {len(schemes)}")

    seen_ids: set[str] = set()
    seen_lower: set[str] = set()
    for index, scheme in enumerate(schemes):
        if not isinstance(scheme, dict):
            raise ValueError(f"Scheme #{index + 1} must be a JSON object")
        sid = _validate_scheme_id(scheme.get("id"), f"schemes[{index}].id")
        if sid in seen_ids or sid.lower() in seen_lower:
            raise ValueError(f"Duplicate or case-colliding scheme id: {sid!r}")
        seen_ids.add(sid)
        seen_lower.add(sid.lower())
        _validate_output_pair(job_dir, str(scheme.get("out_dir", "final")), scheme.get("snow_out_dir"))

    # Ready representatives and scene coverage
    ready_statuses = {"ready", "done", "final_error"}
    representatives = [r for r in job["images"] if r.get("representative") and r.get("status") in ready_statuses]
    if not representatives:
        raise ValueError("No ready representative images found")
    if strict:
        all_groups = {r.get("scene_group") for r in job["images"] if r.get("status") in ready_statuses and r.get("scene_group")}
        rep_groups = {r.get("scene_group") for r in representatives}
        if all_groups - rep_groups:
            raise ValueError(
                f"Every scene group must have at least one representative for previews; missing groups: {sorted(all_groups - rep_groups)}. "
                "Re-run machine-analysis with --ids covering all scene groups and re-seal analysis."
            )

    # Structural + parameter + design validation first (before reference lookup so 1-scheme / bad design tests fail on their true cause)
    for scheme in schemes:
        validate_scheme_design(scheme, analysis, job_version=int(job.get("version", 1)), allowed_reference_ids=None)

    if any(r.get("mask_path") for r in job["images"] if r.get("status") in ready_statuses) and not job.get("masks_approved"):
        raise RuntimeError("Cleanup masks have not been approved; review cleanup masks and run approve-masks before propose so previews render the real cleanup result")

    if strict:
        ref_info = validate_reference_research(job_dir, job, fixture_references=fixture_references)
        expected_all_groups = {g["id"] for g in analysis["visual"]["scene_groups"]}
        validate_reference_scene_coverage(ref_info, expected_all_groups)
        allowed_ref_ids = set(ref_info["reference_ids"])
        for scheme in schemes:
            # Bind reference_ids validation into validate_scheme_design as well
            validate_scheme_design(scheme, analysis, job_version=2, allowed_reference_ids=allowed_ref_ids)
        reference_digest = ref_info["digest"]
        fixture_flag = bool(ref_info.get("fixture_references"))
    else:
        reference_digest = None
        fixture_flag = False

    staging = job_dir / f".propose-staging-{uuid.uuid4().hex}"
    staging.mkdir(parents=True, exist_ok=True)
    proposals_obj: dict[str, Any] | None = None
    try:
        analysis_digest = analysis.get("digest") if analysis else job.get("analysis_digest")
        proposal_run_id = uuid.uuid4().hex
        preview_scheme_entries = []
        proposal_summaries = []
        render_map_for_distinct: dict[str, dict[str, Any]] = {}
        original_imgs: dict[str, np.ndarray] = {}
        result_imgs: dict[tuple[str, str], np.ndarray] = {}
        cell_info: dict[tuple[str, str], dict[str, Any]] = {}
        face_crop_cache: dict[str, tuple[int, int, int, int]] = {}
        face_boxes_cache: dict[str, list[list[float]]] = {}
        shared_overview_hashes: dict[str, str] = {}

        # Pre-compute unified face crop boxes on original previews so every scheme uses identical crop coordinates
        original_preview_cache: dict[str, np.ndarray] = {}
        for record in representatives:
            rid = record["id"]
            ws = resolve_working_source(job_dir, record)
            orig_small, _ = read_rgb(ws, max_side=1800)
            original_preview_cache[rid] = orig_small
            original_imgs[rid] = orig_small
            face_boxes_cache[rid] = _safe_face_boxes(orig_small)
            _unified_face_crop_box(rid, orig_small, face_boxes_cache[rid], face_crop_cache)

        for scheme in schemes:
            sid = scheme["id"]
            scheme_name = str(scheme.get("name") or sid)
            scheme_file_obj = dict(scheme)
            scheme_file_obj["analysis_digest"] = analysis_digest
            atomic_write_json(staging / "schemes" / f"{sid}.json", scheme_file_obj)
            try:
                create_cube(scheme_file_obj.get("grade") or {}, staging / "schemes" / f"{sid}.cube", size=17)
            except Exception:
                pass

            render_map_for_distinct[sid] = {}
            preview_items = []
            retouch_previews = []
            for record in representatives:
                rid = record["id"]
                rendered = _process_pixels(job_dir, job, scheme_file_obj, record, max_side=1800)
                before = rendered["original"]
                after = rendered["result"]
                graded = rendered["graded"]

                comparison_rel = (Path("proposal-previews") / f"{sid}-{rid}.jpg").as_posix()
                comp_title = f"{sid}"
                snow_enabled = bool(rendered["snow_report"].get("enabled"))
                snow_skipped = bool(rendered["snow_report"].get("skipped"))
                cleanup_applied = bool(rendered["cleanup_report"].get("cleanup_applied"))
                retouch_applied = bool(rendered.get("retouch_applied"))
                cell_info[(sid, rid)] = {
                    "cleanup": cleanup_applied,
                    "retouch": retouch_applied,
                    "snow": snow_enabled,
                    "snow_skipped": snow_skipped,
                    "snow_reason": rendered["snow_report"].get("reason") or "",
                }
                tags = []
                if cleanup_applied:
                    tags.append("清理")
                if retouch_applied:
                    tags.append("精修")
                tags.append("调色")
                tags.append("已加雪花" if snow_enabled else ("无雪(场景跳过)" if snow_skipped else "无雪"))
                comparison(before, after, staging / comparison_rel, f"{rid} | {sid}", right_label=f"效果（{'+'.join(tags)}）")
                effect_info = _readable_image_under(staging, comparison_rel)

                detail_images = []
                crop_box = face_crop_cache.get(rid)
                if crop_box is not None:
                    left, top, right, bottom = crop_box
                    detail_rel = (Path("proposal-previews") / f"{sid}-{rid}-detail.jpg").as_posix()
                    comparison(before[top:bottom, left:right], after[top:bottom, left:right], staging / detail_rel, f"{sid} 面部统一局部", right_label="面部精修+调色效果")
                    detail_images.append(_readable_image_under(staging, detail_rel))

                preview_items.append({
                    "image_id": rid,
                    "scene_group": record.get("scene_group"),
                    "effect_image": effect_info["path"],
                    "sha256": effect_info["sha256"],
                    "detail_images": detail_images,
                    "input_fingerprint": compute_base_input_fingerprint(job_dir, job, record),
                    "snow_applied": bool(rendered["snow_report"].get("enabled")),
                    "snow_skipped_reason": rendered["snow_report"].get("reason"),
                    "cleanup_applied": bool(rendered["cleanup_report"].get("cleanup_applied")),
                    "grade_change_delta_e00": (rendered["color_report"].get("grade_change") or {}).get("mean_delta_e00"),
                })
                result_imgs[(sid, rid)] = after
                render_map_for_distinct[sid][rid] = small_render(graded)
                if rendered.get("retouch_report"):
                    retouch_previews.append({"image_id": rid, "report": rendered["retouch_report"]})

            preview_scheme_entries.append({
                "id": sid,
                "scheme_digest": sha256_json(scheme_file_obj),
                "items": preview_items,
            })
            proposal_summaries.append({
                **scheme_file_obj,
                "name": scheme_name,
                "previews_count": len(preview_items),
                "retouch_previews": retouch_previews,
            })

        # Shared unified face comparison sheet per face-containing representative
        for record in representatives:
            rid = record["id"]
            crop_box = face_crop_cache.get(rid)
            if crop_box is None:
                continue
            left, top, right, bottom = crop_box
            orig_crop = original_preview_cache[rid][top:bottom, left:right]
            result_crops = {s["id"]: result_imgs[(s["id"], rid)][top:bottom, left:right] for s in schemes}
            shared_rel = (Path("proposal-previews") / f"面部统一细节对比-{rid}.jpg").as_posix()
            _build_face_overview(staging / shared_rel, rid, schemes, orig_crop, result_crops)
            shared_overview_hashes[shared_rel] = sha256_file(staging / shared_rel)
            for entry in preview_scheme_entries:
                for item in entry["items"]:
                    if item["image_id"] == rid:
                        item["shared_detail_overview"] = shared_rel

        # CIEDE2000 distinctness on pre-snow graded renders (snow noise cannot fake colour grade variety)
        distinctness = distinctness_report(render_map_for_distinct) if strict else None
        if strict and not distinctness.get("pass"):
            raise ValueError(
                f"Scheme distinctness gate failed: pairwise mean CIEDE2000={distinctness.get('mean_delta_e00')} "
                f"(min {distinctness.get('min_mean_delta_e')}), worst-scene min CIEDE2000={distinctness.get('min_scene_delta_e00')} "
                f"(min {distinctness.get('min_scene_delta_e')}). Design genuinely different tonal/colour directions."
            )

        proposals_obj = {
            "version": int(job.get("version", 1)),
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "proposal_run_id": proposal_run_id,
            "analysis_digest": analysis_digest,
            "reference_digest": reference_digest,
            "fixture_references": fixture_flag,
            "distinctness": distinctness,
            "schemes": proposal_summaries,
        }
        atomic_write_json(staging / "proposals.json", proposals_obj)

        board_path = staging / "方案总览.jpg"
        _build_overview_board(board_path, schemes, representatives, original_imgs, result_imgs, cell_info=cell_info)
        overview_info = _readable_image_under(staging, "方案总览.jpg")

        manifest = {
            "version": int(job.get("version", 1)),
            "proposal_run_id": proposal_run_id,
            "analysis_digest": analysis_digest,
            "proposal_digest": sha256_json(proposals_obj),
            "reference_digest": reference_digest,
            "fixture_references": fixture_flag,
            "overview_sha256": overview_info["sha256"],
            "shared_detail_overviews": shared_overview_hashes,
            "base_inputs": {
                r["id"]: compute_base_input_fingerprint(job_dir, job, r)
                for r in job["images"] if r.get("status") in ready_statuses
            },
            "schemes": preview_scheme_entries,
        }
        atomic_write_json(staging / "preview-manifest.json", manifest)

        # Self-check staged files BEFORE touching live proposals/approvals
        for entry in manifest["schemes"]:
            for item in entry["items"]:
                info = _readable_image_under(staging, item["effect_image"])
                if info["sha256"] != item["sha256"]:
                    raise RuntimeError("Staged preview verification failed on effect image hash")
                for d in item.get("detail_images") or []:
                    di = _readable_image_under(staging, d["path"])
                    if di["sha256"] != d["sha256"]:
                        raise RuntimeError("Staged preview verification failed on detail image hash")

        # Atomic-style directory swap with rollback on failure
        token_hex = uuid.uuid4().hex
        moved_backups: list[tuple[Path, Path]] = []
        placed_new: list[Path] = []
        try:
            for name in ("schemes", "proposal-previews"):
                live = job_dir / name
                if live.exists():
                    backup = job_dir / f".old-{name}-{token_hex}"
                    os.replace(live, backup)
                    moved_backups.append((live, backup))
            for name in ("schemes", "proposal-previews"):
                os.replace(staging / name, job_dir / name)
                placed_new.append(job_dir / name)
            for name in ("proposals.json", "preview-manifest.json", "方案总览.jpg"):
                os.replace(staging / name, job_dir / name)
                placed_new.append(job_dir / name)
        except Exception:
            for path in reversed(placed_new):
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    path.unlink(missing_ok=True)
            for live, backup in reversed(moved_backups):
                if backup.exists():
                    os.replace(backup, live)
            raise
        for _, backup in moved_backups:
            shutil.rmtree(backup, ignore_errors=True)

        job["status"] = "awaiting_selection"
        job["approved"] = False
        job["approval_token"] = None
        job["proposal_run_id"] = proposal_run_id
        job["reference_digest"] = reference_digest
        for key in ("selected_scheme_id", "scheme_digest", "snow_variant_scheme_id", "snow_variant_scheme_digest", "preview_delivery"):
            job.pop(key, None)
        save_job(job_dir, job)
        return proposals_obj
    finally:
        shutil.rmtree(staging, ignore_errors=True)


# ---------------------------------------------------------------------------
# Approval & batch finalization
# ---------------------------------------------------------------------------

def approve(job_dir: Path, scheme_id: str, confirmation: str, snow_scheme_id: str | None = None) -> dict[str, Any]:
    job_dir, job = load_job(job_dir)
    strict = int(job.get("version", 1)) >= 2
    if strict:
        require_sealed_analysis(job_dir, job)
    if not confirmation or not confirmation.strip():
        raise ValueError("User confirmation text is required to approve a scheme")
    _validate_scheme_id(scheme_id, "scheme_id")
    if any(r.get("mask_path") for r in job["images"]) and not job.get("masks_approved"):
        raise RuntimeError("Cleanup masks have not been approved")
    allowed_statuses = {"awaiting_selection", "approved"} if strict else {"awaiting_selection", "approved", "proposed"}
    if job.get("status") not in allowed_statuses:
        raise RuntimeError(f"Job is not ready for approval: {job.get('status')}")

    scheme_path = job_dir / "schemes" / f"{scheme_id}.json"
    if not scheme_path.is_file():
        raise ValueError(f"Unknown scheme id: {scheme_id}")
    scheme = json.loads(scheme_path.read_text(encoding="utf-8"))

    manifest_digest = validate_preview_manifest(job_dir, job, scheme_id)
    if strict:
        manifest = json.loads((job_dir / "preview-manifest.json").read_text(encoding="utf-8"))
        delivery = job.get("preview_delivery")
        if not delivery or delivery.get("manifest_digest") != manifest_digest:
            raise RuntimeError("Reference effect previews must be delivered to the user (send the actual images, then run deliver-previews) before approval")
        if delivery.get("proposal_digest") != manifest.get("proposal_digest") or delivery.get("reference_digest") != manifest.get("reference_digest"):
            raise RuntimeError("Preview delivery attestation does not match current proposals/reference digest; deliver previews again")

    snow_scheme = None
    if snow_scheme_id:
        _validate_scheme_id(snow_scheme_id, "snow_scheme_id")
        snow_path = job_dir / "schemes" / f"{snow_scheme_id}.json"
        if not snow_path.is_file():
            raise ValueError(f"Unknown snow variant scheme: {snow_scheme_id}")
        snow_scheme = json.loads(snow_path.read_text(encoding="utf-8"))
        if not snow_scheme.get("snow") or not isinstance(snow_scheme.get("snow"), dict):
            raise ValueError(f"Snow variant scheme {snow_scheme_id} must define a non-empty snow object")
        validate_grade_overrides(snow_scheme.get("grade") or {}, allow_designed=True)

    job["selected_scheme_id"] = scheme_id
    job["scheme_digest"] = sha256_json(scheme)
    job["snow_variant_scheme_id"] = snow_scheme_id
    job["snow_variant_scheme_digest"] = sha256_json(snow_scheme) if snow_scheme else None
    job["approved"] = True
    job["status"] = "approved"
    job["masks_confirmation"] = job.get("masks_confirmation")
    job["approval_token"] = sha256_json(approval_payload(job_dir, job, scheme))
    save_job(job_dir, job)
    return {"status": "approved", "scheme": scheme_id, "snow_scheme": snow_scheme_id, "approval_token": job["approval_token"]}


def finalize(
    job_dir: Path,
    output_format: str = "jpg",
    resume: bool = False,
    only: list[str] | None = None,
    out_dir: str = "final",
    snow_out_dir: str | None = None,
    snow_scheme_id: str | None = None,
) -> dict[str, Any]:
    from snow_engine import stable_seed as _stable_seed  # noqa: F401 (ensures deterministic seed parity)

    job_dir, job = load_job(job_dir)
    strict = int(job.get("version", 1)) >= 2
    if strict:
        require_sealed_analysis(job_dir, job)
    if not job.get("approved") or job.get("status") not in {"approved", "processing", "completed", "completed_with_errors"}:
        raise RuntimeError("Batch finalization is locked until the user confirms and approves a proposal")
    if any(r.get("mask_path") for r in job["images"]) and not job.get("masks_approved"):
        raise RuntimeError("Cleanup masks have not been approved")

    selected_id = job.get("selected_scheme_id")
    _validate_scheme_id(selected_id, "selected_scheme_id")
    scheme_path = job_dir / "schemes" / f"{selected_id}.json"
    if not scheme_path.is_file():
        raise RuntimeError("Approved scheme file is missing; propose and approve again")
    scheme = json.loads(scheme_path.read_text(encoding="utf-8"))
    token = sha256_json(approval_payload(job_dir, job, scheme))
    if token != job.get("approval_token") or sha256_json(scheme) != job.get("scheme_digest"):
        raise RuntimeError("Scheme or source files changed after approval; request approval again")

    if strict:
        validate_preview_manifest(job_dir, job, selected_id)

    out_norm, snow_norm = _validate_output_pair(job_dir, out_dir, snow_out_dir)
    if output_format not in {"jpg", "png", "tif"}:
        raise ValueError(f"Unsupported output_format: {output_format}")
    extension = f".{output_format}"

    snow_scheme = None
    if snow_norm:
        resolved_snow_id = snow_scheme_id or job.get("snow_variant_scheme_id") or selected_id
        _validate_scheme_id(resolved_snow_id, "snow_scheme_id")
        if strict and resolved_snow_id != selected_id:
            if job.get("snow_variant_scheme_id") != resolved_snow_id:
                raise RuntimeError("Snow variant scheme was not approved at approve time (approve --snow-scheme)")
            snow_candidate_path = job_dir / "schemes" / f"{resolved_snow_id}.json"
            if sha256_json(json.loads(snow_candidate_path.read_text(encoding="utf-8"))) != job.get("snow_variant_scheme_digest"):
                raise RuntimeError("Snow variant scheme changed after approval")
        snow_path_file = job_dir / "schemes" / f"{resolved_snow_id}.json"
        if not snow_path_file.is_file():
            raise ValueError(f"Unknown snow scheme: {resolved_snow_id}")
        snow_scheme = json.loads(snow_path_file.read_text(encoding="utf-8"))
        for key in ("grade", "retouch", "auto_exposure", "scene_overrides", "image_overrides"):
            if snow_scheme.get(key) != scheme.get(key):
                raise RuntimeError(f"The snow variant must keep the same {key} as the approved scheme")
        if not snow_scheme.get("snow") or not isinstance(snow_scheme.get("snow"), dict):
            raise RuntimeError("The snow variant scheme must configure snow parameters")

    selected = {value.strip() for value in (only or []) if value.strip()}
    if selected:
        unknown = selected - {r["id"] for r in job["images"]}
        if unknown:
            raise ValueError(f"Unknown record ids: {sorted(unknown)}")

    partial = bool(selected) or out_norm != "final"
    previous_status = job.get("status")
    output_root = job_dir / Path(*out_norm.split("/"))
    output_root.mkdir(parents=True, exist_ok=True)
    snow_root = (job_dir / Path(*snow_norm.split("/"))) if snow_norm else None
    if snow_root is not None:
        snow_root.mkdir(parents=True, exist_ok=True)

    if not partial:
        job["status"] = "processing"
        save_job(job_dir, job)

    reports: list[dict[str, Any]] = []
    snow_errors = 0

    def _provenance_ok(record: dict[str, Any], key: str, path: Path, expected_scheme_digest: str) -> bool:
        prov = (record.get("output_provenance") or {}).get(key)
        if not prov or not path.is_file():
            return False
        if prov.get("approval_token") != job.get("approval_token") or prov.get("scheme_digest") != expected_scheme_digest:
            return False
        if prov.get("base_input_fp") != sha256_json(compute_base_input_fingerprint(job_dir, job, record)):
            return False
        try:
            if prov.get("file_sha256") != sha256_file(path):
                return False
        except OSError:
            return False
        return True

    def _record_provenance(record: dict[str, Any], key: str, path: Path, expected_scheme_digest: str) -> None:
        record.setdefault("output_provenance", {})[key] = {
            "approval_token": job.get("approval_token"),
            "scheme_digest": expected_scheme_digest,
            "base_input_fp": sha256_json(compute_base_input_fingerprint(job_dir, job, record)),
            "file_sha256": sha256_file(path),
            "written_at": datetime.now().isoformat(timespec="seconds"),
        }

    for record in job["images"]:
        if selected and record["id"] not in selected:
            continue
        if record["status"] not in {"ready", "done", "final_error"}:
            reports.append({"id": record["id"], "status": "skipped", "reason": record.get("error", "decode error")})
            continue
        final_path = (output_root / Path(record["relative_path"]).with_suffix(extension)).resolve()
        if output_root.resolve() not in final_path.parents:
            raise RuntimeError(f"Unsafe output path traversal detected for {record['relative_path']}")
        snow_path = (snow_root / Path(record["relative_path"]).with_suffix(extension)).resolve() if snow_root is not None else None
        prov_key = out_norm
        snow_prov_key = f"{out_norm}::{snow_norm}" if snow_norm else None

        report_item: dict[str, Any] = {
            "id": record["id"],
            "source": record["relative_path"],
        }
        pipeline_result: dict[str, Any] | None = None
        metadata_report: dict[str, Any] | None = None
        try:
            main_resumed = False
            if resume and _provenance_ok(record, prov_key, final_path, job["scheme_digest"]):
                with Image.open(final_path) as im:
                    fw, fh = im.size
                md = preserve_metadata(record["source"], final_path, fw, fh)
                if md["ok"]:
                    main_resumed = True
            # Legacy v1 fallback when no provenance existed yet and resume requested
            if resume and not main_resumed and not strict and prov_key not in (record.get("output_provenance") or {}) and final_path.is_file():
                with Image.open(final_path) as im:
                    fw, fh = im.size
                md = preserve_metadata(record["source"], final_path, fw, fh)
                if md["ok"]:
                    main_resumed = True

            snow_resumed = False
            if snow_path is not None and resume and snow_prov_key and _provenance_ok(record, snow_prov_key, snow_path, sha256_json(snow_scheme or scheme)):
                with Image.open(snow_path) as im:
                    sw, sh = im.size
                smd = preserve_metadata(record["source"], snow_path, sw, sh)
                if smd["ok"]:
                    snow_resumed = True

            need_main = not main_resumed
            need_snow = snow_path is not None and not snow_resumed

            if need_main or need_snow:
                pipeline_result = _process_pixels(
                    job_dir, job, scheme, record,
                    max_side=None,
                    snow_scheme_override=snow_scheme if (need_snow and snow_scheme is not None) else None,
                )
                if need_main:
                    save_rgb(final_path, pipeline_result["result"], metadata={"icc": pipeline_result["source_metadata"].get("icc")}, depth=16 if output_format == "tif" else 8)
                if need_snow and snow_path is not None and snow_scheme is not None:
                    snow_cfg_eff = scheme_for_record(snow_scheme, record).get("snow")
                    snow_rgb, _ = _apply_snow_stage(
                        pipeline_result["graded"], snow_cfg_eff, pipeline_result["scene"],
                        record["id"], pipeline_result["face_boxes"],
                    )
                    save_rgb(snow_path, snow_rgb, metadata={"icc": pipeline_result["source_metadata"].get("icc")}, depth=16 if output_format == "tif" else 8)
            # Metadata verification (and full EXIF inheritance from original source) on every output
            with Image.open(final_path) as im_check:
                fw, fh = im_check.size
            metadata_report = preserve_metadata(record["source"], final_path, fw, fh)
            if not metadata_report["ok"]:
                raise RuntimeError(
                    "Metadata verification failed: "
                    f"failed_checks={metadata_report.get('failed_checks')}; "
                    f"missing_exif={metadata_report.get('missing_exif_fields', [])[:8]}; "
                    f"missing_required={metadata_report.get('missing_required_fields', [])[:8]}; "
                    f"orientation_ok={metadata_report.get('orientation_ok')}; "
                    f"pixel_dimensions_ok={metadata_report.get('pixel_dimensions_ok')}"
                )

            item_status = "resumed" if main_resumed else "done"
            report_item.update({
                "status": item_status,
                "output": str(final_path.relative_to(job_dir)),
                "sha256": sha256_file(final_path),
                "width": int(fw),
                "height": int(fh),
                "metadata": metadata_report,
            })
            if not partial and out_norm == "final":
                record["final_output"] = str(final_path.relative_to(job_dir))
                record["metadata_report"] = metadata_report
            if out_norm != "final":
                record.setdefault("alt_outputs", {})[out_norm] = str(final_path.relative_to(job_dir))
                record.setdefault("alt_metadata_reports", {})[out_norm] = metadata_report
            _record_provenance(record, prov_key, final_path, job["scheme_digest"])
            if not partial:
                record["status"] = "done"
                if pipeline_result is not None:
                    record["retouch_report"] = pipeline_result["retouch_report"]
                    record["color_report"] = pipeline_result["color_report"]
                record.pop("final_error", None)

            if snow_path is not None and snow_scheme is not None and snow_norm:
                snow_md = preserve_metadata(record["source"], snow_path, fw, fh)
                snow_item: dict[str, Any] = {"output": str(snow_path.relative_to(job_dir)), "sha256": sha256_file(snow_path), "metadata_ok": snow_md["ok"], "metadata": snow_md}
                try:
                    if not snow_md["ok"]:
                        raise RuntimeError(
                            "Snow variant metadata verification failed: "
                            f"failed_checks={snow_md.get('failed_checks')}; "
                            f"missing_exif={snow_md.get('missing_exif_fields', [])[:8]}"
                        )
                    _record_provenance(record, str(snow_prov_key), snow_path, sha256_json(snow_scheme))
                    if record.get("representative"):
                        orig_small, _ = read_rgb(record["source"] if record["source"].lower().endswith((".jpg", ".jpeg", ".png")) else resolve_working_source(job_dir, record), max_side=1400)
                        snow_small, _ = read_rgb(snow_path, max_side=1400)
                        comparison(orig_small, snow_small, snow_root / f"{record['id']}-before-after.jpg", f"{snow_scheme['id']} 雪花变体", right_label="雪花成品")  # type: ignore[arg-type]
                    snow_item["status"] = "resumed" if snow_resumed else "done"
                    report_item["snow_output"] = snow_item
                    record.setdefault("alt_outputs", {})[snow_norm] = str(snow_path.relative_to(job_dir))
                except Exception as snow_exc:
                    snow_errors += 1
                    snow_item["status"] = "error"
                    snow_item["error"] = str(snow_exc)
                    report_item["snow_output"] = snow_item

            reports.append(report_item)
        except Exception as exc:
            if not partial:
                record["status"] = "final_error"
                record["final_error"] = str(exc)
            if metadata_report is not None and not metadata_report.get("ok", True):
                record["metadata_report"] = metadata_report
            reports.append({
                "id": record["id"], "source": record["relative_path"], "status": "error", "error": str(exc),
                **({"metadata": metadata_report} if metadata_report is not None and not metadata_report.get("ok", True) else {}),
            })
        save_job(job_dir, job)
        print(json.dumps(reports[-1], ensure_ascii=False), flush=True)

    report = {
        "job": str(job_dir),
        "scheme": scheme["id"],
        "output_dir": out_norm,
        "selected": sorted(selected) if selected else None,
        "partial": partial,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "items": reports,
        "done": sum(r["status"] in {"done", "resumed"} for r in reports),
        "errors": sum(r["status"] == "error" for r in reports),
    }
    if snow_root is not None and snow_scheme is not None and snow_norm:
        report["snow_output_dir"] = snow_norm
        report["snow_scheme"] = snow_scheme["id"]
        report["snow_errors"] = snow_errors
        snow_items = [r["snow_output"] for r in reports if r.get("snow_output")]
        snow_done = sum(1 for item in snow_items if item.get("status") in {"done", "resumed"})
        alt_report = {
            "job": str(job_dir),
            "base_scheme": scheme["id"],
            "scheme": snow_scheme["id"],
            "output_dir": snow_norm,
            "created_at": report["created_at"],
            "done": snow_done,
            "items": [{"id": r["id"], **r["snow_output"]} for r in reports if r.get("snow_output")],
            "errors": snow_errors,
        }
        alt_report_name = f"final-report-{snow_norm.replace('/', '_')}" + ("-partial" if selected else "") + ".json"
        atomic_write_json(job_dir / alt_report_name, alt_report)

    report_name = "final-report.json" if not partial else f"final-report-{out_norm.replace('/', '_')}" + ("-partial" if selected else "") + ".json"
    atomic_write_json(job_dir / report_name, report)
    if partial:
        # Partial exports never change the main job's lifecycle state or approval status.
        job["status"] = previous_status
    else:
        job["status"] = "completed" if report["errors"] == 0 and snow_errors == 0 else "completed_with_errors"
    save_job(job_dir, job)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor")

    p = sub.add_parser("scan")
    p.add_argument("--input", required=True)
    p.add_argument("--job", required=True)
    p.add_argument("--workflow-version", type=int, default=2)
    p.add_argument("--self-test", action="store_true", help="Mark this job as an automated self-test job (enables fixture-only testing hooks)")

    p = sub.add_parser("propose")
    p.add_argument("--job", required=True)
    p.add_argument("--schemes", required=True)
    p.add_argument("--fixture-references", action="store_true", help="Self-test only: allow fixture reference JSON on a scan --self-test job")

    p = sub.add_parser("deliver-previews")
    p.add_argument("--job", required=True)
    p.add_argument("--confirmation", required=True)

    for name in ("approve", "reselect"):
        p = sub.add_parser(name)
        p.add_argument("--job", required=True)
        p.add_argument("--scheme", required=True)
        p.add_argument("--confirmation", required=True)
        p.add_argument("--snow-scheme")

    p = sub.add_parser("finalize")
    p.add_argument("--job", required=True)
    p.add_argument("--format", default="jpg", choices=["jpg", "png", "tif"])
    p.add_argument("--resume", action="store_true")
    p.add_argument("--only")
    p.add_argument("--out-dir", default="final")
    p.add_argument("--snow-out-dir")
    p.add_argument("--snow-scheme")

    args = parser.parse_args()
    if args.command == "doctor":
        print(json.dumps(doctor(), ensure_ascii=False, indent=2))
    elif args.command == "scan":
        job = scan(Path(args.input), Path(args.job), args.workflow_version, self_test=args.self_test)
        print(json.dumps({"ok": True, "job": str(Path(args.job).resolve()), "images": len(job["images"]), "ready": sum(r["status"] == "ready" for r in job["images"]), "version": job["version"]}, ensure_ascii=False))
    elif args.command == "propose":
        result = propose(Path(args.job), Path(args.schemes), fixture_references=args.fixture_references)
        print(json.dumps({"ok": True, "status": "awaiting_selection", "schemes": [s["id"] for s in result["schemes"]], "proposal_run_id": result["proposal_run_id"]}, ensure_ascii=False))
    elif args.command == "deliver-previews":
        print(json.dumps(confirm_previews_delivered(Path(args.job), args.confirmation), ensure_ascii=False))
    elif args.command in {"approve", "reselect"}:
        result = approve(Path(args.job), args.scheme, args.confirmation, snow_scheme_id=args.snow_scheme)
        print(json.dumps({"ok": True, "status": result["status"], "scheme": result["scheme"]}, ensure_ascii=False))
    elif args.command == "finalize":
        result = finalize(
            Path(args.job), args.format, args.resume,
            [v.strip() for v in args.only.split(",") if v.strip()] if args.only else None,
            args.out_dir, args.snow_out_dir, args.snow_scheme,
        )
        snow_errs = int(result.get("snow_errors", 0) or 0)
        ok_flag = int(result["errors"]) == 0 and snow_errs == 0
        failed_items = [
            {"id": r.get("id"), "status": r.get("status"), "error": r.get("error") or (r.get("snow_output") or {}).get("error")}
            for r in result.get("items", [])
            if r.get("status") == "error" or (r.get("snow_output") or {}).get("status") == "error"
        ]
        print(json.dumps({
            "ok": ok_flag,
            "status": ("completed" if ok_flag else "completed_with_errors"),
            "done": result["done"],
            "errors": result["errors"],
            "snow_errors": snow_errs,
            "failed_items": failed_items,
            "report": str(Path(args.job).resolve() / ("final-report.json" if not result["partial"] else "see final-report-*.json")),
        }, ensure_ascii=False))
        if not ok_flag:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
