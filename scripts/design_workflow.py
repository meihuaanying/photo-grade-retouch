#!/usr/bin/env python3
"""Mandatory analysis and design contracts for general photography workflows.

The agent supplies the visual review after looking at the photographs.  This module
adds machine evidence, validates scene coverage, and seals both into a digest that
must be referenced by every colour/retouch proposal.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from color_engine import (
    analyze_rgb,
    grade_has_effective_adjustment,
    palette_rgb,
    read_rgb,
    validate_grade_overrides,
)
from io_utils import atomic_save_pil, atomic_write_json, resolve_working_source, sha256_json


def digest_json(value: Any) -> str:
    return sha256_json(value)


def deep_merge(base: Any, override: Any) -> Any:
    if not isinstance(base, dict) or not isinstance(override, dict):
        return override
    result = dict(base)
    for key, value in override.items():
        result[key] = deep_merge(result[key], value) if key in result and isinstance(result[key], dict) and isinstance(value, dict) else value
    return result


def scheme_for_record(scheme: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    effective = dict(scheme)
    group = str(record.get("scene_group", ""))
    if group and isinstance(scheme.get("scene_overrides"), dict) and group in scheme["scene_overrides"]:
        effective = deep_merge(effective, scheme["scene_overrides"][group])
    if isinstance(scheme.get("image_overrides"), dict) and record.get("id") in scheme["image_overrides"]:
        effective = deep_merge(effective, scheme["image_overrides"][record["id"]])
    return effective


def retouch_for_record(scheme: dict[str, Any], record: dict[str, Any], strict_v2: bool = False) -> dict[str, Any]:
    from retouch_engine import validate_retouch_overrides

    effective = scheme_for_record(scheme, record)
    raw = effective.get("retouch", {}) or {}
    clean = validate_retouch_overrides(raw, strict_v2=strict_v2)
    if raw and clean.get("engine") == "professional" and "engine" not in raw:
        clean["engine"] = "professional"
    return clean


def _load_job(job_dir: Path) -> dict[str, Any]:
    return json.loads((job_dir / "job.json").read_text(encoding="utf-8"))


def _save_job(job_dir: Path, job: dict[str, Any]) -> None:
    atomic_write_json(job_dir / "job.json", job)


def _source_for_record(job_dir: Path, record: dict[str, Any]) -> Path:
    if record.get("working_source"):
        return resolve_working_source(job_dir, record)
    base = job_dir / "work" / "base" / f"{record['id']}.tif"
    if base.is_file():
        return base
    return Path(record["source"]).resolve()


def _region_metrics(rgb: np.ndarray, mask: np.ndarray) -> dict[str, Any] | None:
    selected = mask > 0
    count = int(selected.sum())
    if count < 32:
        return None
    pixels = rgb[selected]
    lum = np.sum(pixels * np.array([0.2126, 0.7152, 0.0722], dtype=np.float32), axis=1)
    hsv = cv2.cvtColor(pixels.reshape(1, -1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)
    lab = cv2.cvtColor(pixels.reshape(1, -1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)
    return {
        "pixels": count,
        "frame_ratio": round(count / (rgb.shape[0] * rgb.shape[1]), 6),
        "luminance_percentiles": {str(p): round(float(v), 5) for p, v in zip([5, 25, 50, 75, 95], np.percentile(lum, [5, 25, 50, 75, 95]))},
        "luminance_mean": round(float(lum.mean()), 5),
        "mean_rgb": [round(float(v), 5) for v in pixels.mean(axis=0)],
        "saturation_mean": round(float(hsv[:, 1].mean()), 5),
        "lab_mean": [round(float(v), 4) for v in lab.mean(axis=0)],
        "highlight_clip_pct": round(float((lum > 0.985).mean() * 100), 4),
        "shadow_clip_pct": round(float((lum < 0.015).mean() * 100), 4),
    }


def _mask_overlay(rgb: np.ndarray, labels: np.ndarray) -> np.ndarray:
    from portrait_pro_engine import APPAREL, BACKGROUND, BODY_SKIN_IDS, CLOTH_IDS, EYEGLASS, FACE_NECK, HAIR

    colors = np.zeros((*labels.shape, 3), np.float32)
    colors[labels == BACKGROUND] = (0.12, 0.14, 0.17)
    colors[labels == HAIR] = (0.75, 0.25, 0.55)
    colors[labels == FACE_NECK] = (0.95, 0.68, 0.45)
    colors[np.isin(labels, BODY_SKIN_IDS)] = (0.95, 0.68, 0.45)
    colors[np.isin(labels, CLOTH_IDS)] = (0.20, 0.65, 0.85)
    colors[labels == EYEGLASS] = (0.85, 0.85, 0.25)
    return np.clip(rgb * 0.55 + colors * 0.45, 0, 1)


def machine_analysis(job_dir: Path, ids: list[str] | None = None) -> dict[str, Any]:
    from portrait_pro_engine import BACKGROUND, BODY_SKIN_IDS, CLOTH_IDS, HAIR, _face_quality, detect_faces, detect_landmarks, understand

    job_dir = job_dir.resolve()
    job = _load_job(job_dir)
    ready = [r for r in job["images"] if r.get("status") in {"ready", "done", "final_error"}]
    selected_ids = set(ids or [r["id"] for r in ready if r.get("representative")])
    if not selected_ids:
        raise ValueError("Select at least one representative image for analysis")
    unknown = selected_ids - {r["id"] for r in ready}
    if unknown:
        raise ValueError(f"Unknown or unavailable analysis ids: {sorted(unknown)}")
    if len(selected_ids) > 8:
        raise ValueError("Use at most 8 detailed representative images; classify the rest into scene groups")
    out = job_dir / "analysis"
    mask_dir = out / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for record in job["images"]:
        record["representative"] = record["id"] in selected_ids
    for record in ready:
        if not record["representative"]:
            continue
        source = _source_for_record(job_dir, record)
        rgb, _ = read_rgb(source, max_side=1600)
        faces = detect_faces(rgb)
        poses = detect_landmarks(rgb, pose=True)
        labels = np.zeros(rgb.shape[:2], np.uint8)
        backend = "not_applicable_no_person_detected"
        warnings: list[str] = []
        details: dict[str, Any] = {}
        if faces or poses:
            understanding = understand(rgb, faces, poses, "auto", use_normals=False)
            labels = understanding.labels
            backend = understanding.backend
            warnings = list(understanding.warnings or [])
            details = dict(understanding.details or {})
        regions = {"background": _region_metrics(rgb, labels == BACKGROUND)}
        if faces or poses:
            regions.update({
                "skin": _region_metrics(rgb, np.isin(labels, BODY_SKIN_IDS)),
                "hair": _region_metrics(rgb, labels == HAIR),
                "clothing": _region_metrics(rgb, np.isin(labels, CLOTH_IDS)),
                "subject": _region_metrics(rgb, labels != BACKGROUND),
            })
        face_items = []
        for points in faces:
            face_items.append(_face_quality(rgb, points))
        if faces or poses:
            overlay = _mask_overlay(rgb, labels)
            atomic_save_pil(Image.fromarray(np.round(overlay * 255).astype(np.uint8)), mask_dir / f"{record['id']}-regions.jpg", quality=92)
        records.append({
            "id": record["id"],
            "source_used": str(source),
            "metrics": analyze_rgb(rgb),
            "palette": palette_rgb(rgb),
            "faces_detected": len(faces),
            "face_quality": face_items,
            "pose_detected": bool(poses),
            "semantic_backend": backend,
            "semantic_details": details,
            "semantic_warnings": warnings,
            "region_metrics": regions,
            "mask_preview": str(Path("analysis") / "masks" / f"{record['id']}-regions.jpg") if faces or poses else None,
            "limitations": "Machine metrics are evidence only; light direction, material intent, aesthetic targets and uncertain masks require visual review.",
        })
        print(json.dumps({"analysis": record["id"], "faces": len(faces), "pose": bool(poses), "backend": backend}, ensure_ascii=False), flush=True)
    report = {
        "version": 2,
        "status": "machine_ready",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "representative_ids": [r["id"] for r in records],
        "images": records,
    }
    atomic_write_json(out / "machine-analysis.json", report)
    job["analysis_status"] = "machine_ready"
    _save_job(job_dir, job)
    return report


def _text(value: Any, minimum: int = 2) -> bool:
    return isinstance(value, str) and len(value.strip()) >= minimum


_PLACEHOLDERS = {
    "默认", "无", "暂无", "待定", "略", "同上", "常规", "正常", "随意", "看情况", "未知",
    "n/a", "na", "none", "null", "nil", "tbd", "todo", "test", "placeholder", "无要求",
}


def _non_placeholder_text(value: Any, minimum: int, where: str) -> None:
    if not _text(value, minimum):
        raise ValueError(f"{where} requires specific non-empty text (min {minimum} chars)")
    stripped = value.strip()
    compact = "".join(ch for ch in stripped.lower() if ch not in " .。,，-_/：:、")
    placeholders_norm = {"".join(ch for ch in p if ch not in " .。,，-_/：:、") for p in _PLACEHOLDERS}
    if compact in placeholders_norm:
        raise ValueError(f"{where} contains placeholder text {value!r}; write concrete design reasoning for this batch")
    if minimum >= 4 and len(set(compact)) <= 1:
        raise ValueError(f"{where} looks like repeated filler characters: {value!r}")


def _required_texts(item: dict[str, Any], fields: list[str], where: str) -> None:
    for field in fields:
        if not _text(item.get(field)):
            raise ValueError(f"{where} requires non-empty {field}")


def _required_design_texts(item: dict[str, Any], fields: list[str], where: str, minimum: int = 4) -> None:
    for field in fields:
        _non_placeholder_text(item.get(field), minimum, f"{where}.{field}")


_SCENE_ALIASES = {
    "indoor": "indoor", "室内": "indoor", "屋内": "indoor", "室内环境": "indoor",
    "outdoor": "outdoor", "室外": "outdoor", "户外": "outdoor", "外景": "outdoor",
}


def normalize_scene_label(value: Any) -> str:
    if value is None or not str(value).strip():
        return "unknown"
    key = str(value).strip().lower()
    if key in _SCENE_ALIASES:
        return _SCENE_ALIASES[key]
    raise ValueError(f"scene/environment must be 'indoor' or 'outdoor', got {value!r}")


def visual_scene_map(visual: dict[str, Any]) -> dict[str, str]:
    """Resolve per-image indoor/outdoor/unknown labels from sealed visual-analysis.json."""
    result: dict[str, str] = {}
    for group in visual.get("scene_groups") or []:
        if not isinstance(group, dict):
            continue
        raw = group["scene"] if "scene" in group else group.get("environment")
        gscene = normalize_scene_label(raw)
        for member in group.get("member_ids") or []:
            result[str(member)] = gscene
    for item in visual.get("images") or []:
        if not isinstance(item, dict):
            continue
        if "scene" in item or "environment" in item:
            raw = item["scene"] if "scene" in item else item.get("environment")
            result[str(item["id"])] = normalize_scene_label(raw)
    return result


def validate_visual_analysis(job: dict[str, Any], machine: dict[str, Any], visual: dict[str, Any]) -> None:
    if visual.get("status") != "complete":
        raise ValueError("Visual analysis is not complete")
    for group in visual.get("scene_groups") or []:
        if isinstance(group, dict):
            if "scene" in group or "environment" in group:
                normalize_scene_label(group["scene"] if "scene" in group else group.get("environment"))
    for item in visual.get("images") or []:
        if isinstance(item, dict) and ("scene" in item or "environment" in item):
            normalize_scene_label(item["scene"] if "scene" in item else item.get("environment"))
    _required_texts(visual, ["task_type", "material_summary"], "visual analysis")
    groups = visual.get("scene_groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError("At least one scene group is required")
    valid_records = {r["id"]: r for r in job["images"] if r.get("status") in {"ready", "done", "final_error"}}
    all_ids = set(valid_records)
    representative_ids = set(machine.get("representative_ids", []))
    covered: list[str] = []
    group_ids: set[str] = set()
    members_by_group: dict[str, set[str]] = {}
    for index, group in enumerate(groups):
        where = f"scene_groups[{index}]"
        _required_texts(group, ["id", "visual_summary", "lighting_notes", "color_notes"], where)
        if not isinstance(group.get("preservation_priorities"), list) or not group["preservation_priorities"]:
            raise ValueError(f"{where} requires preservation_priorities")
        members = group.get("member_ids")
        if not isinstance(members, list) or not members or any(member not in all_ids for member in members):
            raise ValueError(f"{where} has invalid member_ids")
        if group["id"] in group_ids:
            raise ValueError(f"Duplicate scene group: {group['id']}")
        group_ids.add(group["id"])
        members_by_group[group["id"]] = set(members)
        covered.extend(members)
    if set(covered) != all_ids or len(covered) != len(all_ids):
        raise ValueError("Every ready photo must belong to exactly one scene group (overlapping or missing member_ids are rejected)")
    details = visual.get("images")
    if not isinstance(details, list) or not details:
        raise ValueError("Detailed visual images are required")
    raw_detail_ids = [item.get("id") for item in details if isinstance(item, dict)]
    if len(raw_detail_ids) != len(details) or len(set(raw_detail_ids)) != len(raw_detail_ids):
        raise ValueError("Duplicate or invalid ids in visual analysis images list")
    detail_by_id = {item["id"]: item for item in details}
    if set(detail_by_id) != representative_ids or not representative_ids:
        raise ValueError("Detailed visual review must cover every machine-analysis representative (and contain no extras)")
    machine_by_id = {item["id"]: item for item in machine["images"]}
    reviewed_groups = set()
    for image_id, item in detail_by_id.items():
        where = f"visual image {image_id}"
        _required_texts(item, ["scene_group", "visual_observations", "lighting_notes", "color_notes", "confidence"], where)
        if item["scene_group"] not in group_ids:
            raise ValueError(f"{where} references an unknown scene group")
        if image_id not in members_by_group.get(item["scene_group"], set()):
            raise ValueError(f"{where} scene_group={item['scene_group']} does not match the scene group that contains image id {image_id}")
        reviewed_groups.add(item["scene_group"])
        subject = item.get("subject_review")
        if not isinstance(subject, dict):
            raise ValueError(f"{where} requires subject_review")
        _required_texts(subject, ["subject", "materials_colors", "background"], f"{where}.subject_review")
        machine_item = machine_by_id.get(image_id, {})
        if machine_item.get("faces_detected", 0) > 0 or machine_item.get("pose_detected"):
            portrait = item.get("portrait_review")
            if not isinstance(portrait, dict):
                raise ValueError(f"{where} requires portrait_review when a face or body pose is detected")
            _required_texts(portrait, ["skin", "features", "hair", "body_clothing", "geometry"], f"{where}.portrait_review")
    if reviewed_groups != group_ids:
        raise ValueError("Every scene group needs at least one detailed representative review")


def analysis_digest(machine: dict[str, Any], visual: dict[str, Any]) -> str:
    return digest_json({"machine": machine, "visual": visual})


def seal_analysis(job_dir: Path) -> dict[str, Any]:
    job_dir = job_dir.resolve()
    job = _load_job(job_dir)
    folder = job_dir / "analysis"
    machine = json.loads((folder / "machine-analysis.json").read_text(encoding="utf-8"))
    visual = json.loads((folder / "visual-analysis.json").read_text(encoding="utf-8"))
    validate_visual_analysis(job, machine, visual)
    digest = analysis_digest(machine, visual)
    sealed = {"version": 2, "status": "sealed", "sealed_at": datetime.now().isoformat(timespec="seconds"), "analysis_digest": digest}
    atomic_write_json(folder / "analysis.json", sealed)
    group_for_id = {member: group["id"] for group in visual["scene_groups"] for member in group["member_ids"]}
    machine_by_id = {item["id"]: item for item in machine["images"]}
    # Persist per-photo indoor/outdoor labels from the sealed visual review so snow skip_scene
    # works without a separately hand-written scene-classification.json file.
    scene_map = visual_scene_map(visual)
    scene_entries = {r["id"]: {"scene": scene_map.get(r["id"], "unknown")} for r in job["images"]}
    atomic_write_json(
        job_dir / "scene-classification.json",
        {"version": 2, "source": "sealed_visual_analysis", "analysis_digest": digest, "images": scene_entries},
    )
    for record in job["images"]:
        if record["id"] in group_for_id:
            record["scene_group"] = group_for_id[record["id"]]
        record["scene"] = scene_map.get(record["id"], "unknown")
        m = machine_by_id.get(record["id"])
        if m is not None:
            record["is_portrait"] = bool(m.get("faces_detected", 0) > 0 or m.get("pose_detected"))
    job["analysis_status"] = "sealed"
    job["status"] = "analyzed"
    job["analysis_digest"] = digest
    job["approved"] = False
    job["approval_token"] = None
    job.pop("preview_delivery", None)
    _save_job(job_dir, job)
    return sealed


def require_sealed_analysis(job_dir: Path, job: dict[str, Any]) -> dict[str, Any]:
    if int(job.get("version", 1)) < 2:
        return {}
    folder = job_dir / "analysis"
    try:
        machine = json.loads((folder / "machine-analysis.json").read_text(encoding="utf-8"))
        visual = json.loads((folder / "visual-analysis.json").read_text(encoding="utf-8"))
        sealed = json.loads((folder / "analysis.json").read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RuntimeError("Strict workflow requires machine analysis, visual analysis and seal-analysis before proposals") from exc
    validate_visual_analysis(job, machine, visual)
    digest = analysis_digest(machine, visual)
    if sealed.get("status") != "sealed" or sealed.get("analysis_digest") != digest or job.get("analysis_digest") != digest:
        raise RuntimeError("Analysis changed after sealing; run seal-analysis again before designing schemes")
    return {"machine": machine, "visual": visual, "sealed": sealed, "digest": digest}


def _validate_auto_exposure(spec: Any, label: str) -> None:
    if spec is None:
        return
    if not isinstance(spec, dict):
        raise ValueError(f"{label} must be an object")
    allowed = {"mode", "target_median", "target_region", "strength", "min", "max", "fallback"}
    unknown = set(spec) - allowed
    if unknown:
        raise ValueError(f"{label} unsupported keys: {sorted(unknown)}")
    if spec.get("mode", "global") not in {"global", "subject"}:
        raise ValueError(f"{label}.mode must be 'global' or 'subject'")
    if spec.get("target_region", "subject") not in {"subject", "skin"}:
        raise ValueError(f"{label}.target_region must be 'subject' or 'skin'")
    if spec.get("fallback", "global") not in {"global", "error"}:
        raise ValueError(f"{label}.fallback must be 'global' or 'error'")
    for key, lo, hi in (("target_median", 0.01, 1.0), ("strength", 0.01, 2.0), ("min", -3.0, 3.0), ("max", -3.0, 3.0)):
        if key in spec:
            value = spec[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or not lo <= float(value) <= hi:
                raise ValueError(f"{label}.{key} must be in [{lo}, {hi}]")


def validate_scheme_design(
    scheme: dict[str, Any],
    analysis: dict[str, Any],
    job_version: int = 2,
    allowed_reference_ids: set[str] | None = None,
) -> None:
    strict = int(job_version) >= 2
    if not strict and allowed_reference_ids is None:
        return
    scheme_id = str(scheme.get("id", ""))
    if scheme.get("analysis_digest") != analysis.get("digest"):
        raise ValueError(f"Scheme {scheme_id} is not bound to the sealed analysis digest")

    groups = analysis["visual"]["scene_groups"]
    expected_groups = {group["id"] for group in groups}
    machine_by_id = {item["id"]: item for item in analysis["machine"]["images"]}

    # Override scope keys must be known scene groups / safe image ids and contain only scheme-level keys.
    scene_overrides = scheme.get("scene_overrides") or {}
    if not isinstance(scene_overrides, dict) or set(scene_overrides) - expected_groups:
        raise ValueError(f"Scheme {scheme_id} scene_overrides contains unknown scene group ids: {sorted(set(scene_overrides) - expected_groups if isinstance(scene_overrides, dict) else scene_overrides)}")
    image_overrides = scheme.get("image_overrides") or {}
    known_image_ids = set(machine_by_id) | {m for g in groups for m in g["member_ids"]}
    if not isinstance(image_overrides, dict) or set(image_overrides) - known_image_ids:
        raise ValueError(f"Scheme {scheme_id} image_overrides contains unknown image ids: {sorted(set(image_overrides) - known_image_ids if isinstance(image_overrides, dict) else image_overrides)}")

    override_allowed_keys = {"grade", "retouch", "auto_exposure", "snow", "color_quality"}
    for scope_label, mapping in (("scene_overrides", scene_overrides), ("image_overrides", image_overrides)):
        for key, sub in mapping.items():
            if not isinstance(sub, dict) or set(sub) - override_allowed_keys:
                raise ValueError(f"{scope_label}[{key}] only accepts scheme-level keys {sorted(override_allowed_keys)}; got {sorted(set(sub) - override_allowed_keys) if isinstance(sub, dict) else sub}")

    # Per-scene / per-representative merged grade + retouch + auto-exposure validation
    from retouch_engine import validate_retouch_overrides
    from snow_engine import merged_snow

    visual_by_id = {v["id"]: v for v in analysis["visual"]["images"]}
    for group in groups:
        gid = group["id"]
        # Pick a representative of this group (fall back to first group member proxy if needed)
        rep_id = next((rid for rid in analysis["machine"]["representative_ids"] if rid in group["member_ids"]), group["member_ids"][0])
        proxy = {
            "id": rep_id,
            "scene_group": gid,
            "metrics": machine_by_id.get(rep_id, {}).get("metrics", {}),
        }
        effective = scheme_for_record(scheme, proxy)
        grade = effective.get("grade", {})
        validate_grade_overrides(grade, allow_designed=True)
        auto = effective.get("auto_exposure")
        _validate_auto_exposure(auto, f"{scheme_id}[{gid}].auto_exposure")
        from photo_workflow import grade_for_record

        applied_grade = grade_for_record(scheme, proxy)
        if not grade_has_effective_adjustment(applied_grade):
            raise ValueError(
                f"Scheme {scheme_id} has no effective tonal/colour adjustment for scene group {gid} "
                "(empty grade or grain-only grade is not a real colour design)"
            )
        retouch_raw = effective.get("retouch", {}) or {}
        validate_retouch_overrides(retouch_raw, strict_v2=strict)
        if effective.get("snow"):
            merged_snow(effective["snow"])
        if effective.get("color_quality") is not None:
            from region_color_engine import evaluate_color_quality

            # Validate config keys/ranges only (render check runs on actual pixels during propose)
            evaluate_color_quality(
                np.full((32, 32, 3), 0.5, np.float32),
                np.full((32, 32, 3), 0.5, np.float32),
                effective["color_quality"],
            )

    design = scheme.get("design")
    if not isinstance(design, dict):
        raise ValueError(f"Scheme {scheme_id} requires a design rationale")
    _required_design_texts(design, ["intent", "reference_basis", "risks"], f"scheme {scheme_id}.design", minimum=8)
    for field, required in {
        "tone_plan": ["blacks", "midtones", "highlights", "subject_background"],
        "color_plan": ["white_balance", "key_colors", "saturation", "harmony"],
        "region_plan": ["skin_or_subject", "clothing_or_material", "background"],
    }.items():
        section = design.get(field)
        if not isinstance(section, dict):
            raise ValueError(f"Scheme {scheme_id} missing {field}")
        _required_design_texts(section, required, f"scheme {scheme_id}.{field}", minimum=4)
    has_faces = any(item.get("faces_detected", 0) > 0 or item.get("pose_detected") for item in analysis["machine"]["images"])
    if has_faces:
        portrait = design.get("portrait_plan")
        if not isinstance(portrait, dict):
            raise ValueError(f"Scheme {scheme_id} requires portrait_plan")
        _required_design_texts(portrait, ["skin", "features", "hair", "body", "geometry"], f"scheme {scheme_id}.portrait_plan", minimum=4)
    scene_plans = design.get("scene_plans")
    if not isinstance(scene_plans, dict) or set(scene_plans) != expected_groups:
        raise ValueError(f"Scheme {scheme_id} must provide design.scene_plans for every scene group")
    for group_id in sorted(expected_groups):
        plan = scene_plans[group_id]
        if not isinstance(plan, dict):
            raise ValueError(f"Scene plan {group_id} must be an object")
        _required_design_texts(plan, ["tone", "color", "regions", "retouch"], f"scheme {scheme_id}.scene_plans.{group_id}", minimum=4)
        group_members = set(next(g["member_ids"] for g in groups if g["id"] == group_id))
        group_has_person = any(
            machine_by_id.get(rid, {}).get("faces_detected", 0) > 0 or machine_by_id.get(rid, {}).get("pose_detected")
            for rid in group_members
        ) or any(visual_by_id.get(rid, {}).get("portrait_review") for rid in group_members)
        if group_has_person:
            _required_design_texts(plan, ["portrait_geometry"], f"scheme {scheme_id}.scene_plans.{group_id}", minimum=4)

    if allowed_reference_ids is not None:
        ref_ids = scheme.get("reference_ids")
        if not isinstance(ref_ids, list) or not ref_ids or not all(isinstance(r, str) and r in allowed_reference_ids for r in ref_ids):
            raise ValueError(
                f"Scheme {scheme_id} reference_ids must be a non-empty subset of the verified reference ids in reference-research.json "
                f"(available: {sorted(allowed_reference_ids)})"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("machine-analysis", "seal-analysis"):
        p = sub.add_parser(name)
        p.add_argument("--job", required=True)
        if name == "machine-analysis":
            p.add_argument("--ids", help="Optional comma-separated representative ids; use images from every scene group")
    args = parser.parse_args()
    if args.command == "machine-analysis":
        result = machine_analysis(Path(args.job), [v.strip() for v in args.ids.split(",") if v.strip()] if args.ids else None)
    else:
        result = seal_analysis(Path(args.job))
    print(json.dumps({"ok": True, "status": result.get("status"), "digest": result.get("analysis_digest")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
