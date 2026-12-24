#!/usr/bin/env python3
"""Mandatory analysis and design contracts for general photography workflows.

The agent supplies the visual review after looking at the photographs.  This module
adds machine evidence, validates scene coverage, and seals both into a digest that
must be referenced by every colour/retouch proposal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from color_engine import analyze_rgb, palette_rgb, read_rgb


def digest_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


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
    if isinstance(scheme.get("image_overrides"), dict) and record["id"] in scheme["image_overrides"]:
        effective = deep_merge(effective, scheme["image_overrides"][record["id"]])
    return effective


def retouch_for_record(scheme: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    return dict(scheme_for_record(scheme, record).get("retouch", {}) or {})


def _load_job(job_dir: Path) -> dict[str, Any]:
    return json.loads((job_dir / "job.json").read_text(encoding="utf-8"))


def _save_job(job_dir: Path, job: dict[str, Any]) -> None:
    (job_dir / "job.json").write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")


def _source_for_record(job_dir: Path, record: dict[str, Any]) -> Path:
    base = job_dir / "work" / "base" / f"{record['id']}.tif"
    if base.is_file():
        return base
    return Path(record.get("working_source") or record["source"])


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
    ready = [r for r in job["images"] if r.get("status") == "ready"]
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
    for record in ready:
        record["representative"] = record["id"] in selected_ids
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
            Image.fromarray(np.round(overlay * 255).astype(np.uint8)).save(mask_dir / f"{record['id']}-regions.jpg", quality=92)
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
    (out / "machine-analysis.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    job["analysis_status"] = "machine_ready"
    _save_job(job_dir, job)
    return report


def _text(value: Any, minimum: int = 2) -> bool:
    return isinstance(value, str) and len(value.strip()) >= minimum


def _required_texts(item: dict[str, Any], fields: list[str], where: str) -> None:
    for field in fields:
        if not _text(item.get(field)):
            raise ValueError(f"{where} requires non-empty {field}")


def validate_visual_analysis(job: dict[str, Any], machine: dict[str, Any], visual: dict[str, Any]) -> None:
    if visual.get("status") != "complete":
        raise ValueError("Visual analysis is not complete")
    _required_texts(visual, ["task_type", "material_summary"], "visual analysis")
    groups = visual.get("scene_groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError("At least one scene group is required")
    all_ids = {r["id"] for r in job["images"]}
    representative_ids = set(machine.get("representative_ids", []))
    covered: list[str] = []
    group_ids: set[str] = set()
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
        covered.extend(members)
    if set(covered) != all_ids or len(covered) != len(all_ids):
        raise ValueError("Every photo must belong to exactly one scene group")
    details = visual.get("images")
    if not isinstance(details, list):
        raise ValueError("Detailed visual images are required")
    detail_by_id = {item.get("id"): item for item in details if isinstance(item, dict)}
    if set(detail_by_id) != representative_ids:
        raise ValueError("Detailed visual review must cover every machine-analysis representative")
    machine_by_id = {item["id"]: item for item in machine["images"]}
    reviewed_groups = set()
    for image_id, item in detail_by_id.items():
        where = f"visual image {image_id}"
        _required_texts(item, ["scene_group", "visual_observations", "lighting_notes", "color_notes", "confidence"], where)
        if item["scene_group"] not in group_ids:
            raise ValueError(f"{where} references an unknown scene group")
        reviewed_groups.add(item["scene_group"])
        subject = item.get("subject_review")
        if not isinstance(subject, dict):
            raise ValueError(f"{where} requires subject_review")
        _required_texts(subject, ["subject", "materials_colors", "background"], f"{where}.subject_review")
        if machine_by_id[image_id].get("faces_detected", 0) > 0:
            portrait = item.get("portrait_review")
            if not isinstance(portrait, dict):
                raise ValueError(f"{where} requires portrait_review when a face is detected")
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
    (folder / "analysis.json").write_text(json.dumps(sealed, ensure_ascii=False, indent=2), encoding="utf-8")
    group_for_id = {member: group["id"] for group in visual["scene_groups"] for member in group["member_ids"]}
    for record in job["images"]:
        record["scene_group"] = group_for_id[record["id"]]
    job["analysis_status"] = "sealed"
    job["analysis_digest"] = digest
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


def validate_scheme_design(scheme: dict[str, Any], analysis: dict[str, Any], job_version: int = 2) -> None:
    if int(job_version) < 2:
        return
    if scheme.get("analysis_digest") != analysis.get("digest"):
        raise ValueError(f"Scheme {scheme.get('id')} is not bound to the sealed analysis digest")
    design = scheme.get("design")
    if not isinstance(design, dict):
        raise ValueError(f"Scheme {scheme.get('id')} requires a design rationale")
    _required_texts(design, ["intent", "reference_basis", "risks"], f"scheme {scheme.get('id')}.design")
    for field, required in {
        "tone_plan": ["blacks", "midtones", "highlights", "subject_background"],
        "color_plan": ["white_balance", "key_colors", "saturation", "harmony"],
        "region_plan": ["skin_or_subject", "clothing_or_material", "background"],
    }.items():
        section = design.get(field)
        if not isinstance(section, dict):
            raise ValueError(f"Scheme {scheme.get('id')} missing {field}")
        _required_texts(section, required, f"scheme {scheme.get('id')}.{field}")
    has_faces = any(item.get("faces_detected", 0) > 0 for item in analysis["machine"]["images"])
    if has_faces:
        portrait = design.get("portrait_plan")
        if not isinstance(portrait, dict):
            raise ValueError(f"Scheme {scheme.get('id')} requires portrait_plan")
        _required_texts(portrait, ["skin", "features", "hair", "body", "geometry"], f"scheme {scheme.get('id')}.portrait_plan")
    scene_plans = design.get("scene_plans")
    expected_groups = {group["id"] for group in analysis["visual"]["scene_groups"]}
    if not isinstance(scene_plans, dict) or set(scene_plans) != expected_groups:
        raise ValueError(f"Scheme {scheme.get('id')} must provide design.scene_plans for every scene group")
    machine_by_id = {item["id"]: item for item in analysis["machine"]["images"]}
    for visual_image in analysis["visual"]["images"]:
        group_id = visual_image["scene_group"]
        plan = scene_plans[group_id]
        if not isinstance(plan, dict):
            raise ValueError(f"Scene plan {group_id} must be an object")
        _required_texts(plan, ["tone", "color", "regions", "retouch"], f"scheme {scheme.get('id')}.scene_plans.{group_id}")
        if machine_by_id[visual_image["id"]].get("faces_detected", 0) > 0:
            _required_texts(plan, ["portrait_geometry"], f"scheme {scheme.get('id')}.scene_plans.{group_id}")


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
