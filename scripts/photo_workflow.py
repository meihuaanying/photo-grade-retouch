#!/usr/bin/env python3
"""Folder-to-final photo workflow with a mandatory proposal approval gate."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import subprocess
import sys
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from color_engine import IMAGE_EXTENSIONS, RAW_EXTENSIONS, analyze_rgb, apply_grade, comparison, create_cube, read_rgb, save_rgb
from design_workflow import require_sealed_analysis, retouch_for_record, scheme_for_record, validate_scheme_design
from metadata_engine import exiftool_version, find_exiftool, preserve_metadata
from region_color_engine import apply_designed_grade, distinctness_report, evaluate_color_quality, small_render

from runtime_config import COMFY_ROOT, DARKTABLE, LIGHTROOM, PHOTOSHOP, TOOL_HOME


EXCLUDED_PARTS = {"豆包修图输出", ".doubao-photo", "__pycache__"}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def read_gray(path: str | Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Cannot read grayscale image: {path}")
    return image


def approval_payload(job_dir: Path, job: dict[str, Any], scheme: dict[str, Any]) -> dict[str, Any]:
    masks = []
    for record in job["images"]:
        if record.get("mask_path"):
            masks.append([record["id"], sha256_file(job_dir / record["mask_path"])])
    payload = {
        "scheme": scheme,
        "sources": [[r["source"], r["sha256"]] for r in job["images"]],
        "masks": masks,
        "masks_confirmation": job.get("masks_confirmation"),
    }
    if int(job.get("version", 1)) >= 2:
        payload["analysis_digest"] = job.get("analysis_digest")
        payload["preview_delivery_digest"] = (job.get("preview_delivery") or {}).get("manifest_digest")
    return payload


def load_job(path: str | Path) -> tuple[Path, dict[str, Any]]:
    job_dir = Path(path).resolve()
    return job_dir, json.loads((job_dir / "job.json").read_text(encoding="utf-8"))


def save_job(job_dir: Path, job: dict[str, Any]) -> None:
    (job_dir / "job.json").write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")


def http_json(url: str, timeout: int = 5) -> Any:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=timeout) as response:
        return json.load(response)


def decode_raw(source: Path, output: Path, max_side: int | None = None) -> None:
    if not DARKTABLE.exists():
        raise RuntimeError(f"darktable-cli not found: {DARKTABLE}")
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
    effective = scheme_for_record(scheme, record)
    grade = dict(effective.get("grade", {}))
    auto = effective.get("auto_exposure") or {}
    if auto and str(auto.get("mode", "global")) == "subject":
        grade["_subject_exposure"] = auto
        return grade
    if auto:
        median = float(record.get("metrics", {}).get("luminance", {}).get("50", 0))
        target = float(auto.get("target_median", 0))
        if median > 0.01 and target > 0:
            strength = float(auto.get("strength", 0.75))
            minimum = float(auto.get("min", -0.35))
            maximum = float(auto.get("max", 1.1))
            offset = float(np.clip(math.log2(target / median) * strength, minimum, maximum))
            grade["exposure"] = float(grade.get("exposure", 0)) + offset
    return grade


def doctor() -> dict[str, Any]:
    packages = {}
    for name in ["numpy", "opencv-python-headless", "pillow", "scipy", "scikit-image", "rawpy", "colour-science", "mediapipe", "transformers", "torch", "iopaint", "tifffile"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    result: dict[str, Any] = {
        "python": sys.version,
        "packages": packages,
        "darktable_cli": str(DARKTABLE) if DARKTABLE.exists() else None,
        "photoshop": str(PHOTOSHOP) if PHOTOSHOP and PHOTOSHOP.is_file() else None,
        "lightroom": str(LIGHTROOM) if LIGHTROOM and LIGHTROOM.is_file() else None,
        "pixcake_mcp": "optional_external_integration_not_required",
        "lama_backend": "standalone_big_lama_jit_not_iopaint_cli",
        "tool_home": str(TOOL_HOME),
    }
    try:
        result["exiftool"] = {"ready": True, "path": str(find_exiftool()), "version": exiftool_version()}
    except Exception as exc:
        result["exiftool"] = {"ready": False, "error": str(exc)}
    model_paths = {
        "grounding_dino": TOOL_HOME / "models" / "grounding-dino-tiny" / "model.safetensors",
        "sam2": TOOL_HOME / "models" / "sam2.1-hiera-base-plus" / "model.safetensors",
        "big_lama": TOOL_HOME / "models" / "lama" / "big-lama.pt",
        "face_landmarker": TOOL_HOME / "models" / "mediapipe" / "face_landmarker.task",
        "pose_landmarker": TOOL_HOME / "models" / "mediapipe" / "pose_landmarker_lite.task",
    }
    result["models"] = {name: {"ready": path.is_file(), "bytes": path.stat().st_size if path.is_file() else 0, "path": str(path)} for name, path in model_paths.items()}
    try:
        import torch
        result["gpu"] = {"cuda": torch.cuda.is_available(), "name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "cuda_version": torch.version.cuda}
    except Exception as exc:
        result["gpu"] = {"error": str(exc)}
    try:
        stats = http_json("http://127.0.0.1:8188/system_stats", 3)
        result["comfyui"] = {"ready": True, "version": stats["system"]["comfyui_version"], "device": stats["devices"][0]["name"]}
    except Exception:
        result["comfyui"] = {"ready": False, "hint": "Start the bundled local server before using generative fill"}
    return result


def scan(input_dir: Path, job_dir: Path, workflow_version: int = 2) -> None:
    input_dir = input_dir.resolve()
    job_dir = job_dir.resolve()
    if not input_dir.is_dir():
        raise ValueError(f"Input folder does not exist: {input_dir}")
    if input_dir not in job_dir.parents:
        raise ValueError("The job folder must be a separate child folder inside the input folder")
    if (job_dir / "job.json").exists():
        raise ValueError("This job already exists; resume it instead of overwriting")
    for folder in ["previews", "work/base", "work/cleaned", "work/retouched", "schemes", "proposal-previews", "final", "detections", "masks", "references"]:
        (job_dir / folder).mkdir(parents=True, exist_ok=True)
    files = []
    for path in input_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if job_dir in path.parents or any(part in EXCLUDED_PARTS for part in path.parts):
            continue
        if path.name.startswith("~$"):
            continue
        files.append(path)
    files = sorted(set(files), key=lambda p: str(p).lower())
    if not files:
        raise ValueError("No supported photos found")
    job: dict[str, Any] = {
        "version": int(workflow_version),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input_dir": str(input_dir),
        "status": "scanning",
        "analysis_status": "pending" if int(workflow_version) >= 2 else "legacy_not_required",
        "approved": False,
        "approval_token": None,
        "masks_approved": False,
        "images": [],
    }
    save_job(job_dir, job)
    representative_indices = sorted(set([0, len(files) // 2, len(files) - 1]))
    for index, source in enumerate(files):
        record: dict[str, Any] = {
            "id": f"img_{index + 1:04d}",
            "source": str(source),
            "relative_path": str(source.relative_to(input_dir)),
            "extension": source.suffix.lower(),
            "raw": source.suffix.lower() in RAW_EXTENSIONS,
            "sha256": sha256_file(source),
            "representative": index in representative_indices,
        }
        try:
            working = source
            if record["raw"]:
                working = job_dir / "work" / "base" / f"{record['id']}.tif"
                decode_raw(source, working)
                record["working_source"] = str(working)
            rgb, _ = read_rgb(working)
            preview = job_dir / "previews" / f"{record['id']}.jpg"
            save_rgb(preview, cv2.resize(rgb, None, fx=min(1, 1600 / max(rgb.shape[:2])), fy=min(1, 1600 / max(rgb.shape[:2])), interpolation=cv2.INTER_AREA) if max(rgb.shape[:2]) > 1600 else rgb, quality=90)
            record["preview"] = str(preview.relative_to(job_dir))
            record["width"] = int(rgb.shape[1])
            record["height"] = int(rgb.shape[0])
            record["metrics"] = analyze_rgb(rgb)
            record["status"] = "ready"
        except Exception as exc:
            record["status"] = "error"
            record["error"] = str(exc)
        job["images"].append(record)
        save_job(job_dir, job)
        print(json.dumps({"index": index + 1, "total": len(files), "file": record["relative_path"], "status": record["status"]}, ensure_ascii=False), flush=True)
    if not any(r["status"] == "ready" for r in job["images"]):
        raise RuntimeError("No photo could be decoded")
    job["status"] = "scanned"
    save_job(job_dir, job)


def make_proposal_board(job_dir: Path, proposals: list[dict[str, Any]]) -> Path:
    panels = []
    for proposal in proposals:
        if not proposal["comparisons"]:
            continue
        im = Image.open(job_dir / proposal["comparisons"][0]).convert("RGB")
        im.thumbnail((1500, 760), Image.Resampling.LANCZOS)
        panel = Image.new("RGB", (1500, im.height + 62), "#17191D")
        panel.paste(im, ((1500 - im.width) // 2, 62))
        draw = ImageDraw.Draw(panel)
        try:
            font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 25)
        except OSError:
            font = ImageFont.load_default()
        draw.text((18, 15), f"{proposal['id']}  {proposal['name']}", font=font, fill="#F1F3F6")
        panels.append(panel)
    if len(panels) != len(proposals):
        raise RuntimeError("Every scheme needs at least one rendered reference effect image")
    board = job_dir / "方案总览.jpg"
    canvas = Image.new("RGB", (1500, sum(p.height for p in panels)), "#17191D")
    y = 0
    for panel in panels:
        canvas.paste(panel, (0, y))
        y += panel.height
    canvas.save(board, quality=92)
    return board


def _readable_image(job_dir: Path, relative: str) -> dict[str, Any]:
    if not relative or Path(relative).is_absolute():
        raise RuntimeError("Reference effect image paths must be relative to the job")
    path = (job_dir / relative).resolve()
    if job_dir.resolve() not in path.parents or not path.is_file():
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


def validate_preview_manifest(job_dir: Path, job: dict[str, Any], scheme_id: str | None = None) -> str:
    """Verify real, readable before/after images for every scheme and scene group."""
    manifest_path = job_dir / "preview-manifest.json"
    proposals_path = job_dir / "proposals.json"
    if not manifest_path.is_file() or not proposals_path.is_file():
        raise RuntimeError("Reference effect previews have not been generated; run propose first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    proposals = json.loads(proposals_path.read_text(encoding="utf-8"))
    if manifest.get("analysis_digest") != job.get("analysis_digest") or manifest.get("proposal_digest") != sha256_json(proposals):
        raise RuntimeError("Reference effect previews do not match the current analysis and proposals")
    expected_representatives = {r["id"]: r.get("scene_group") for r in job["images"] if r.get("representative") and r.get("status") in {"ready", "done", "final_error"}}
    expected_groups = {r.get("scene_group") for r in job["images"] if r.get("representative") and r.get("status") in {"ready", "done", "final_error"}}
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
        if {item.get("scene_group") for item in items} != expected_groups:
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
    _readable_image(job_dir, "方案总览.jpg")
    return sha256_file(manifest_path)


def confirm_previews_delivered(job_dir: Path, confirmation: str) -> dict[str, Any]:
    """Record that the agent actually delivered the manifest images to the user."""
    job_dir, job = load_job(job_dir)
    if int(job.get("version", 1)) < 2:
        raise RuntimeError("Preview delivery attestation is required for v2 workflows")
    if job.get("status") != "awaiting_selection":
        raise RuntimeError(f"Job is not awaiting preview delivery: {job.get('status')}")
    if not confirmation.strip():
        raise ValueError("A delivery attestation is required after sending the actual effect images")
    manifest_digest = validate_preview_manifest(job_dir, job)
    job["preview_delivery"] = {
        "manifest_digest": manifest_digest,
        "confirmation": confirmation.strip(),
        "delivered_at": datetime.now().isoformat(timespec="seconds"),
    }
    save_job(job_dir, job)
    return {"status": "previews_delivered", "manifest_digest": manifest_digest}


def propose(job_dir: Path, schemes_path: Path) -> None:
    from retouch_engine import retouch

    job_dir, job = load_job(job_dir)
    strict = int(job.get("version", 1)) >= 2
    analysis = require_sealed_analysis(job_dir, job) if strict else {}
    data = json.loads(schemes_path.read_text(encoding="utf-8"))
    schemes = data.get("schemes", data) if isinstance(data, dict) else data
    if not isinstance(schemes, list) or not 1 <= len(schemes) <= 4:
        raise ValueError("Provide one to four schemes")
    representatives = [r for r in job["images"] if r.get("representative") and r["status"] == "ready"]
    if not representatives:
        raise ValueError("No ready representative images")
    proposals = []
    renders: dict[str, dict[str, np.ndarray]] = {}
    for scheme in schemes:
        scheme_id = str(scheme.get("id", "")).strip()
        if not scheme_id:
            raise ValueError("Every scheme needs a non-empty id")
        validate_scheme_design(scheme, analysis, int(job.get("version", 1)))
        scheme["grade"] = scheme.get("grade", {})
        scheme["retouch"] = scheme.get("retouch", {})
        scheme_path = job_dir / "schemes" / f"{scheme_id}.json"
        scheme_path.write_text(json.dumps(scheme, ensure_ascii=False, indent=2), encoding="utf-8")
        create_cube(scheme["grade"], job_dir / "schemes" / f"{scheme_id}.cube")
        comparisons = []
        preview_items = []
        retouch_previews = []
        color_previews = []
        renders[scheme_id] = {}
        for record in representatives:
            source = Path(record.get("working_source") or record["source"])
            rgb, _ = read_rgb(source, max_side=1800)
            before = rgb.copy()
            retouch_values = retouch_for_record(scheme, record)
            professional = str(retouch_values.get("engine", "")).lower() in {"professional", "pro", "professional-natural"}
            active_keys = {"blemish", "smoothing", "even_tone", "brightness", "face_slim", "body_slim"}
            retouch_report = None
            if professional or any(abs(float(retouch_values.get(key, 0))) > 0 for key in active_keys):
                rgb, retouch_report = retouch(rgb, retouch_values)
                if professional and not (retouch_report.get("quality_gate") or {}).get("pass", False):
                    raise RuntimeError(f"Professional preview quality gate failed for {record['id']}: {retouch_report.get('quality_gate')}")
            pre_grade = rgb.copy()
            applied_grade = grade_for_record(scheme, record)
            if strict:
                graded, color_report = apply_designed_grade(rgb, applied_grade, semantic=str(retouch_values.get("semantic", "auto")))
                color_report["quality_gate"] = evaluate_color_quality(pre_grade, graded, scheme.get("color_quality"))
                if not color_report["quality_gate"]["pass"]:
                    raise RuntimeError(f"Colour preview quality gate failed for {scheme_id}/{record['id']}: {color_report['quality_gate']}")
            else:
                graded = apply_grade(rgb, applied_grade)
                color_report = {"legacy_global_grade": True}
            renders[scheme_id][record["id"]] = small_render(graded)
            relative = Path("proposal-previews") / f"{scheme_id}-{record['id']}.jpg"
            comparison(before, graded, job_dir / relative, f"{scheme_id} {scheme.get('name', '')}")
            comparisons.append(str(relative))
            effect_info = _readable_image(job_dir, str(relative))
            detail_images = []
            face_boxes = (retouch_report or {}).get("face_boxes") or []
            if face_boxes:
                box = max(face_boxes, key=lambda value: max(1.0, float(value[2]) - float(value[0])) * max(1.0, float(value[3]) - float(value[1])))
                x1, y1, x2, y2 = [float(value) for value in box]
                height, width = before.shape[:2]
                face_width, face_height = max(1.0, x2 - x1), max(1.0, y2 - y1)
                left = max(0, round(x1 - face_width * 0.55))
                top = max(0, round(y1 - face_height * 0.65))
                right = min(width, round(x2 + face_width * 0.55))
                bottom = min(height, round(y2 + face_height * 0.75))
                if right - left >= 32 and bottom - top >= 32:
                    detail_relative = Path("proposal-previews") / f"{scheme_id}-{record['id']}-detail.jpg"
                    comparison(before[top:bottom, left:right], graded[top:bottom, left:right], job_dir / detail_relative, f"{scheme_id} 面部/局部细节", right_label="精修与调色效果")
                    detail_images.append(_readable_image(job_dir, str(detail_relative)))
            preview_items.append({
                "image_id": record["id"],
                "scene_group": record.get("scene_group"),
                "effect_image": effect_info["path"],
                "sha256": effect_info["sha256"],
                "width": effect_info["width"],
                "height": effect_info["height"],
                "detail_images": detail_images,
            })
            color_previews.append({"id": record["id"], "report": color_report})
            if retouch_report is not None:
                retouch_previews.append({"id": record["id"], "report": retouch_report})
        proposals.append({"id": scheme_id, "name": scheme.get("name", scheme_id), "description": scheme.get("description", ""), "design": scheme.get("design"), "grade": scheme["grade"], "retouch": scheme["retouch"], "auto_exposure": scheme.get("auto_exposure"), "comparisons": comparisons, "preview_items": preview_items, "retouch_previews": retouch_previews, "color_previews": color_previews})
    distinctness = distinctness_report(renders, data.get("distinctness") if isinstance(data, dict) else None) if strict else {"pass": True, "enabled": False, "legacy": True, "pairs": []}
    payload = {"analysis_digest": analysis.get("digest"), "distinctness": distinctness, "schemes": proposals}
    (job_dir / "proposals.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if not distinctness["pass"]:
        raise RuntimeError(f"Proposal looks are too similar; revise the design or explicitly set distinctness thresholds: {distinctness}")
    make_proposal_board(job_dir, proposals)
    preview_manifest = {
        "version": 1,
        "analysis_digest": analysis.get("digest"),
        "proposal_digest": sha256_json(payload),
        "schemes": [
            {
                "id": proposal["id"],
                "name": proposal["name"],
                "scheme_digest": sha256_json(json.loads((job_dir / "schemes" / f"{proposal['id']}.json").read_text(encoding="utf-8"))),
                "items": proposal["preview_items"],
            }
            for proposal in proposals
        ],
    }
    (job_dir / "preview-manifest.json").write_text(json.dumps(preview_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if strict:
        validate_preview_manifest(job_dir, job)
    job["status"] = "awaiting_selection"
    job["approved"] = False
    job["approval_token"] = None
    job.pop("selected_scheme_id", None)
    job.pop("preview_delivery", None)
    save_job(job_dir, job)


def approve(job_dir: Path, scheme_id: str, confirmation: str) -> None:
    job_dir, job = load_job(job_dir)
    if int(job.get("version", 1)) >= 2:
        require_sealed_analysis(job_dir, job)
    if job.get("status") not in {"awaiting_selection", "approved"}:
        raise RuntimeError(f"Job is not awaiting scheme approval: {job.get('status')}")
    if not confirmation.strip():
        raise ValueError("The user's explicit confirmation text is required")
    if any(r.get("mask_path") for r in job["images"]) and not job.get("masks_approved"):
        raise RuntimeError("Cleanup masks have not been approved")
    scheme_path = job_dir / "schemes" / f"{scheme_id}.json"
    if not scheme_path.exists():
        raise ValueError(f"Unknown scheme: {scheme_id}")
    scheme = json.loads(scheme_path.read_text(encoding="utf-8"))
    if int(job.get("version", 1)) >= 2:
        current_preview_digest = validate_preview_manifest(job_dir, job, scheme_id)
        delivery = job.get("preview_delivery") or {}
        if delivery.get("manifest_digest") != current_preview_digest:
            raise RuntimeError("Reference effect previews must be delivered to the user before scheme approval; run deliver-previews after sending them")
    token = sha256_json(approval_payload(job_dir, job, scheme))
    job["selected_scheme_id"] = scheme_id
    job["scheme_digest"] = sha256_json(scheme)
    job["approval_token"] = token
    job["approval_confirmation"] = confirmation
    job["approved_at"] = datetime.now().isoformat(timespec="seconds")
    job["approved"] = True
    job["status"] = "approved"
    save_job(job_dir, job)


def reselect(job_dir: Path) -> None:
    """Re-open the scheme gate for a new or revised scheme without touching the approved cleanup masks."""
    job_dir, job = load_job(job_dir)
    job["status"] = "awaiting_selection"
    job["approved"] = False
    job["approval_token"] = None
    job.pop("selected_scheme_id", None)
    job.pop("scheme_digest", None)
    save_job(job_dir, job)
    print(json.dumps({"status": "awaiting_selection", "masks_approved": job.get("masks_approved", False)}, ensure_ascii=False))


def run_lama(source: Path, mask: Path, output_dir: Path) -> Path:
    from lama_engine import inpaint

    output_dir.mkdir(parents=True, exist_ok=True)
    rgb, _ = read_rgb(source)
    mask_array = read_gray(mask)
    if mask_array.shape != rgb.shape[:2]:
        mask_array = cv2.resize(mask_array, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    output = output_dir / f"{source.stem}.png"
    save_rgb(output, inpaint(rgb, mask_array))
    return output


def load_scene_map(job_dir: Path) -> dict[str, dict[str, Any]]:
    """Per-photo indoor/outdoor labels written by visual review; used to gate synthetic snow."""
    path = job_dir / "scene-classification.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    images = data.get("images", data)
    if not isinstance(images, dict):
        return {}
    result: dict[str, dict[str, Any]] = {}
    for key, value in images.items():
        result[str(key)] = dict(value) if isinstance(value, dict) else {"scene": str(value)}
    return result


def finalize(job_dir: Path, output_format: str = "jpg", resume: bool = False, only: list[str] | None = None, out_dir: str = "final", snow_out_dir: str | None = None, snow_scheme_id: str | None = None) -> None:
    from retouch_engine import retouch
    from snow_engine import apply_snow, stable_seed

    job_dir, job = load_job(job_dir)
    strict = int(job.get("version", 1)) >= 2
    if strict:
        require_sealed_analysis(job_dir, job)
    if not job.get("approved") or job.get("status") not in {"approved", "processing", "completed", "completed_with_errors"}:
        raise RuntimeError("Finalize is locked until the user approves a proposal")
    scheme = json.loads((job_dir / "schemes" / f"{job['selected_scheme_id']}.json").read_text(encoding="utf-8"))
    if strict:
        current_preview_digest = validate_preview_manifest(job_dir, job, str(job["selected_scheme_id"]))
        if (job.get("preview_delivery") or {}).get("manifest_digest") != current_preview_digest:
            raise RuntimeError("Reference effect previews changed or were not delivered; deliver the current previews and approve again")
    if any(r.get("mask_path") for r in job["images"]) and not job.get("masks_approved"):
        raise RuntimeError("Cleanup masks have not been approved")
    current_images = [dict(r, sha256=sha256_file(r["source"])) for r in job["images"]]
    current_job = {**job, "images": current_images}
    token = sha256_json(approval_payload(job_dir, current_job, scheme))
    if token != job.get("approval_token") or sha256_json(scheme) != job.get("scheme_digest"):
        raise RuntimeError("Scheme or source files changed after approval; request approval again")
    snow_scheme = None
    if snow_out_dir:
        if snow_out_dir == out_dir:
            raise ValueError("The snow output folder must differ from the main output folder")
        snow_scheme_id = snow_scheme_id or job["selected_scheme_id"]
        snow_scheme_path = job_dir / "schemes" / f"{snow_scheme_id}.json"
        if not snow_scheme_path.exists():
            raise ValueError(f"Unknown snow scheme: {snow_scheme_id}")
        snow_scheme = json.loads(snow_scheme_path.read_text(encoding="utf-8"))
        for key in ("grade", "retouch", "auto_exposure", "scene_overrides", "image_overrides"):
            if snow_scheme.get(key) != scheme.get(key):
                raise RuntimeError(f"The snow variant must keep the same {key} as the approved scheme")
        if not (snow_scheme.get("snow") or {}).get("enabled"):
            raise RuntimeError("The snow variant scheme must enable snow")
    scene_map = load_scene_map(job_dir)
    selected = {value.strip() for value in (only or []) if value.strip()}
    if selected:
        unknown = selected - {r["id"] for r in job["images"]}
        if unknown:
            raise ValueError(f"Unknown record ids: {sorted(unknown)}")
    partial = bool(selected) or out_dir != "final"
    previous_status = job.get("status")
    output_root = job_dir / out_dir
    output_root.mkdir(parents=True, exist_ok=True)
    snow_root = None
    if snow_out_dir:
        snow_root = job_dir / snow_out_dir
        snow_root.mkdir(parents=True, exist_ok=True)
    if not partial:
        job["status"] = "processing"
        save_job(job_dir, job)
    reports = []
    snow_errors = 0
    for record in job["images"]:
        if selected and record["id"] not in selected:
            continue
        if record["status"] not in {"ready", "done", "final_error"}:
            reports.append({"id": record["id"], "status": "skipped", "reason": record.get("error", "decode error")})
            continue
        source = Path(record.get("working_source") or record["source"])
        current = source
        extension = ".tif" if output_format == "tif" else ".jpg" if output_format == "jpg" else ".png"
        final_path = output_root / Path(record["relative_path"]).with_suffix(extension)
        snow_path = snow_root / Path(record["relative_path"]).with_suffix(extension) if snow_root is not None else None
        if resume and final_path.exists() and (snow_path is None or snow_path.exists()):
            try:
                check, _ = read_rgb(final_path)
                metadata_report = preserve_metadata(record["source"], final_path, check.shape[1], check.shape[0])
                if out_dir == "final":
                    record["metadata_report"] = metadata_report
                else:
                    record.setdefault("alt_metadata_reports", {})[out_dir] = metadata_report
                if not metadata_report["ok"]:
                    raise RuntimeError(f"Metadata verification failed: {metadata_report['missing_required_fields'] or metadata_report['missing_exif_fields'] or metadata_report['missing_makernote_fields'] or metadata_report['missing_icc_fields'] or metadata_report['warnings'] or ['orientation/ICC']}")
                reports.append({"id": record["id"], "status": "resumed", "output": str(final_path.relative_to(job_dir)), "sha256": sha256_file(final_path), "width": int(check.shape[1]), "height": int(check.shape[0]), "metadata": metadata_report})
                record["status"] = "done"
                if out_dir == "final":
                    record["final_output"] = str(final_path.relative_to(job_dir))
                else:
                    record.setdefault("alt_outputs", {})[out_dir] = str(final_path.relative_to(job_dir))
                if snow_path is not None and snow_path.exists():
                    snow_check, _ = read_rgb(snow_path)
                    snow_metadata = preserve_metadata(record["source"], snow_path, snow_check.shape[1], snow_check.shape[0])
                    if not snow_metadata["ok"]:
                        raise RuntimeError("Snow output metadata verification failed")
                    record.setdefault("alt_metadata_reports", {})[snow_out_dir] = snow_metadata
                    record.setdefault("alt_outputs", {})[snow_out_dir] = str(snow_path.relative_to(job_dir))
                    prior = (record.get("alt_snow_reports") or {}).get(snow_out_dir) or {}
                    snow_state = prior.get("snow")
                    if not snow_state:
                        identical = sha256_file(snow_path) == reports[-1].get("sha256")
                        snow_state = {"enabled": not identical, "applied": not identical, "reason": "derived from output comparison on resume"}
                    reports[-1]["snow_output"] = {"status": "resumed", "scene": prior.get("scene") or (scene_map.get(record["id"]) or {}).get("scene", "unknown"), "snow": snow_state, "output": str(snow_path.relative_to(job_dir)), "sha256": sha256_file(snow_path), "metadata_ok": snow_metadata["ok"]}
            except Exception as exc:
                record["status"] = "final_error"
                record["final_error"] = str(exc)
                reports.append({"id": record["id"], "source": record["relative_path"], "status": "error", "error": str(exc)})
            save_job(job_dir, job)
            print(json.dumps(reports[-1], ensure_ascii=False), flush=True)
            continue
        try:
            if record.get("mask_path"):
                cleaned = run_lama(current, job_dir / record["mask_path"], job_dir / "work" / "cleaned" / record["id"])
                base, _ = read_rgb(current)
                repaired, _ = read_rgb(cleaned)
                if repaired.shape != base.shape:
                    repaired = cv2.resize(repaired, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_CUBIC)
                mask = read_gray(job_dir / record["mask_path"])
                mask = cv2.resize(mask, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_NEAREST)
                alpha = cv2.GaussianBlur((mask > 0).astype(np.float32), (0, 0), 1.0)[..., None]
                alpha *= (mask > 0)[..., None]
                merged = base * (1 - alpha) + repaired * alpha
                current = job_dir / "work" / "cleaned" / f"{record['id']}.tif"
                save_rgb(current, merged, depth=16)
            retouch_values = retouch_for_record(scheme, record) if strict else scheme.get("retouch", {})
            active_keys = {"blemish", "smoothing", "even_tone", "brightness", "face_slim", "body_slim"}
            professional = str(retouch_values.get("engine", "")).lower() in {"professional", "pro", "professional-natural"}
            if professional or any(abs(float(retouch_values.get(key, 0))) > 0 for key in active_keys):
                rgb, _ = read_rgb(current)
                rgb, retouch_report = retouch(rgb, retouch_values)
                if professional and not (retouch_report.get("quality_gate") or {}).get("pass", False):
                    raise RuntimeError(f"Professional portrait quality gate failed: {retouch_report.get('quality_gate')}")
                record["retouch_report"] = retouch_report
                current = job_dir / "work" / "retouched" / f"{record['id']}.tif"
                save_rgb(current, rgb, depth=16)
            rgb, _ = read_rgb(current)
            before_metrics = analyze_rgb(rgb)
            pre_grade = rgb.copy()
            applied_grade = grade_for_record(scheme, record)
            color_report = {"legacy_global_grade": True}
            if strict:
                result, color_report = apply_designed_grade(rgb, applied_grade, semantic=str(retouch_values.get("semantic", "auto")))
                color_report["quality_gate"] = evaluate_color_quality(pre_grade, result, scheme.get("color_quality"))
                if not color_report["quality_gate"]["pass"]:
                    raise RuntimeError(f"Colour quality gate failed before output: {color_report['quality_gate']}")
            else:
                result = apply_grade(rgb, applied_grade)
            snow_report = None
            snow_config = scheme.get("snow") or {}
            scene = (scene_map.get(record["id"]) or {}).get("scene", "unknown")
            if snow_config.get("enabled"):
                if scene in (snow_config.get("skip_scene") or []):
                    snow_report = {"enabled": False, "applied": False, "reason": f"scene={scene}"}
                else:
                    face_boxes = (record.get("retouch_report") or {}).get("face_boxes") or []
                    result, snow_report = apply_snow(result, snow_config, seed=stable_seed(record["id"]), face_boxes=face_boxes)
            save_rgb(final_path, result, depth=16 if output_format == "tif" else 8)
            metadata_report = preserve_metadata(record["source"], final_path, rgb.shape[1], rgb.shape[0])
            if out_dir == "final":
                record["metadata_report"] = metadata_report
            else:
                record.setdefault("alt_metadata_reports", {})[out_dir] = metadata_report
            if not metadata_report["ok"]:
                raise RuntimeError(f"Metadata verification failed: {metadata_report['missing_required_fields'] or metadata_report['missing_exif_fields'] or metadata_report['missing_makernote_fields'] or metadata_report['missing_icc_fields'] or metadata_report['warnings'] or ['orientation/ICC']}")
            check, _ = read_rgb(final_path)
            if check.shape[:2] != rgb.shape[:2]:
                raise RuntimeError(f"Output dimensions changed: {check.shape[:2]} vs {rgb.shape[:2]}")
            after_metrics = analyze_rgb(check)
            if strict:
                final_color_gate = evaluate_color_quality(pre_grade, check, scheme.get("color_quality"))
                color_report["final_file_quality_gate"] = final_color_gate
                if not final_color_gate["pass"]:
                    raise RuntimeError(f"Final file colour quality gate failed: {final_color_gate}")
            record["color_report"] = color_report
            if record.get("representative"):
                original, _ = read_rgb(source, max_side=1800)
                final_preview, _ = read_rgb(final_path, max_side=1800)
                comparison(original, final_preview, output_root / f"{record['id']}-before-after.jpg", f"{scheme['id']} 成品", right_label="成品")
            snow_item = None
            if snow_root is not None:
                snow_item = {"status": "done", "scene": scene}
                try:
                    alt_config = snow_scheme.get("snow") or {}
                    if scene in (alt_config.get("skip_scene") or []):
                        snow_result = result
                        snow_item["snow"] = {"enabled": False, "applied": False, "reason": f"scene={scene}"}
                    else:
                        face_boxes = (record.get("retouch_report") or {}).get("face_boxes") or []
                        snow_result, alt_snow_report = apply_snow(result, alt_config, seed=stable_seed(record["id"]), face_boxes=face_boxes)
                        snow_item["snow"] = alt_snow_report
                    snow_path.parent.mkdir(parents=True, exist_ok=True)
                    save_rgb(snow_path, snow_result, depth=16 if output_format == "tif" else 8)
                    snow_metadata = preserve_metadata(record["source"], snow_path, rgb.shape[1], rgb.shape[0])
                    if not snow_metadata["ok"]:
                        raise RuntimeError(f"Snow output metadata verification failed: {snow_metadata['missing_required_fields'] or snow_metadata['missing_exif_fields'] or snow_metadata['missing_makernote_fields'] or snow_metadata['missing_icc_fields'] or snow_metadata['warnings'] or ['orientation/ICC']}")
                    snow_check, _ = read_rgb(snow_path)
                    if snow_check.shape[:2] != rgb.shape[:2]:
                        raise RuntimeError(f"Snow output dimensions changed: {snow_check.shape[:2]} vs {rgb.shape[:2]}")
                    record.setdefault("alt_metadata_reports", {})[snow_out_dir] = snow_metadata
                    record.setdefault("alt_outputs", {})[snow_out_dir] = str(snow_path.relative_to(job_dir))
                    if record.get("representative"):
                        original, _ = read_rgb(source, max_side=1800)
                        snow_preview, _ = read_rgb(snow_path, max_side=1800)
                        comparison(original, snow_preview, snow_root / f"{record['id']}-before-after.jpg", f"{snow_scheme['id']} 成品", right_label="成品")
                    snow_item.update({"output": str(snow_path.relative_to(job_dir)), "sha256": sha256_file(snow_path), "width": int(snow_check.shape[1]), "height": int(snow_check.shape[0]), "metadata_ok": snow_metadata["ok"]})
                    record.setdefault("alt_snow_reports", {})[snow_out_dir] = {"scene": scene, "snow": snow_item.get("snow")}
                except Exception as exc:
                    snow_errors += 1
                    snow_item = {"status": "error", "scene": scene, "error": str(exc)}
            reports.append({"id": record["id"], "source": record["relative_path"], "status": "done", "output": str(final_path.relative_to(job_dir)), "sha256": sha256_file(final_path), "width": int(check.shape[1]), "height": int(check.shape[0]), "metadata": metadata_report, "applied_exposure": color_report.get("applied_exposure", applied_grade.get("exposure", 0)), "auto_exposure": scheme_for_record(scheme, record).get("auto_exposure") if strict else scheme.get("auto_exposure"), "color_report": color_report, "snow": snow_report, "snow_output": snow_item, "metrics_before": before_metrics, "metrics_after": after_metrics})
            record["status"] = "done"
            if out_dir == "final":
                record["final_output"] = str(final_path.relative_to(job_dir))
            else:
                record.setdefault("alt_outputs", {})[out_dir] = str(final_path.relative_to(job_dir))
        except Exception as exc:
            record["status"] = "final_error"
            record["final_error"] = str(exc)
            reports.append({"id": record["id"], "source": record["relative_path"], "status": "error", "error": str(exc)})
        save_job(job_dir, job)
        print(json.dumps(reports[-1], ensure_ascii=False), flush=True)
    report = {"job": str(job_dir), "scheme": scheme["id"], "output_dir": out_dir, "selected": sorted(selected) if selected else None, "created_at": datetime.now().isoformat(timespec="seconds"), "items": reports, "done": sum(r["status"] in {"done", "resumed"} for r in reports), "errors": sum(r["status"] == "error" for r in reports)}
    if snow_root is not None:
        report["snow_output_dir"] = snow_out_dir
        report["snow_scheme"] = snow_scheme["id"]
        report["snow_errors"] = snow_errors
        snow_items = [r["snow_output"] for r in reports if r.get("snow_output")]
        alt_report = {
            "job": str(job_dir),
            "base_scheme": scheme["id"],
            "scheme": snow_scheme["id"],
            "output_dir": snow_out_dir,
            "created_at": report["created_at"],
            "items": [{"id": r["id"], **r["snow_output"]} for r in reports if r.get("snow_output")],
            "snow_applied": sum(1 for item in snow_items if item.get("status") in {"done", "resumed"} and (item.get("snow") or {}).get("enabled") is True),
            "snow_skipped": sum(1 for item in snow_items if item.get("status") in {"done", "resumed"} and (item.get("snow") or {}).get("enabled") is not True),
            "errors": snow_errors,
        }
        alt_report_name = f"final-report-{snow_out_dir}" + ("-partial" if selected else "") + ".json"
        (job_dir / alt_report_name).write_text(json.dumps(alt_report, ensure_ascii=False, indent=2), encoding="utf-8")
    report_name = "final-report.json"
    if partial:
        report_name = f"final-report-{out_dir}" + ("-partial" if selected else "") + ".json"
    (job_dir / report_name).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if partial and previous_status in {"completed", "completed_with_errors"} and report["errors"] == 0 and snow_errors == 0:
        job["status"] = previous_status
    else:
        job["status"] = "completed" if report["errors"] == 0 and snow_errors == 0 else "completed_with_errors"
    save_job(job_dir, job)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor")
    p = sub.add_parser("scan")
    p.add_argument("--input", required=True)
    p.add_argument("--job", required=True)
    p.add_argument("--workflow-version", type=int, choices=[1, 2], default=2, help="Version 2 enforces sealed analysis and designed grading; version 1 is legacy compatibility")
    p = sub.add_parser("propose")
    p.add_argument("--job", required=True)
    p.add_argument("--schemes", required=True)
    p = sub.add_parser("deliver-previews", help="Attest that all scheme effect images were actually sent to the user")
    p.add_argument("--job", required=True)
    p.add_argument("--confirmation", required=True, help="Brief truthful record of the delivered boards and representative images")
    p = sub.add_parser("approve")
    p.add_argument("--job", required=True)
    p.add_argument("--scheme", required=True)
    p.add_argument("--confirmation", required=True)
    p = sub.add_parser("reselect")
    p.add_argument("--job", required=True)
    p = sub.add_parser("finalize")
    p.add_argument("--job", required=True)
    p.add_argument("--format", choices=["jpg", "png", "tif"], default="jpg")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--only", help="Comma separated record ids; other records are left untouched")
    p.add_argument("--out-dir", default="final", help="Output folder inside the job directory")
    p.add_argument("--snow-out-dir", help="Optional second output folder that adds the snow variant of the same look")
    p.add_argument("--snow-scheme", help="Scheme id that carries the snow settings; defaults to the approved scheme")
    args = parser.parse_args()
    if args.command == "doctor":
        print(json.dumps(doctor(), ensure_ascii=False, indent=2))
        return
    if args.command == "scan":
        scan(Path(args.input), Path(args.job), args.workflow_version)
    elif args.command == "propose":
        propose(Path(args.job), Path(args.schemes))
    elif args.command == "deliver-previews":
        confirm_previews_delivered(Path(args.job), args.confirmation)
    elif args.command == "approve":
        approve(Path(args.job), args.scheme, args.confirmation)
    elif args.command == "reselect":
        reselect(Path(args.job))
    else:
        finalize(Path(args.job), args.format, args.resume, [value.strip() for value in args.only.split(",") if value.strip()] if args.only else None, args.out_dir, args.snow_out_dir, args.snow_scheme)
    print(json.dumps({"ok": True, "job": str(Path(args.job).resolve())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
