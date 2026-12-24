#!/usr/bin/env python3
"""Semantic regional colour grading and objective preview quality checks."""
from __future__ import annotations

import itertools
from typing import Any

import cv2
import numpy as np

from color_engine import DEFAULT_GRADE, analyze_rgb, apply_grade

REGION_ORDER = ("background", "subject", "clothing", "hair", "skin")
REGION_META = {"enabled", "feather", "on_missing", "description"}


def _person_labels(rgb: np.ndarray, semantic: str = "auto"):
    from portrait_pro_engine import detect_faces, detect_landmarks, understand

    faces = detect_faces(rgb)
    poses = detect_landmarks(rgb, pose=True)
    if not faces and not poses:
        return np.zeros(rgb.shape[:2], np.uint8), "no_person_detected", ["No face or pose detected; person-region adjustments cannot be inferred"], len(faces), bool(poses)
    result = understand(rgb, faces, poses, semantic, use_normals=False)
    return result.labels, result.backend, list(result.warnings or []), len(faces), bool(poses)


def _region_mask(labels: np.ndarray, region: str) -> np.ndarray:
    from portrait_pro_engine import BACKGROUND, BODY_SKIN_IDS, CLOTH_IDS, HAIR

    if region == "background":
        return labels == BACKGROUND
    if region == "subject":
        return labels != BACKGROUND
    if region == "skin":
        return np.isin(labels, BODY_SKIN_IDS)
    if region == "hair":
        return labels == HAIR
    if region == "clothing":
        return np.isin(labels, CLOTH_IDS)
    raise ValueError(f"Unknown colour region: {region}")


def _luminance(rgb: np.ndarray) -> np.ndarray:
    return np.sum(rgb * np.array([0.2126, 0.7152, 0.0722], dtype=np.float32), axis=-1)


def apply_designed_grade(rgb: np.ndarray, planned_grade: dict[str, Any], semantic: str = "auto") -> tuple[np.ndarray, dict[str, Any]]:
    """Apply global + regional grade; never silently drops region or auto-exposure keys."""
    planned = dict(planned_grade or {})
    regions = planned.pop("regions", {}) or {}
    subject_auto = planned.pop("_subject_exposure", None)
    skin_protection = float(planned.pop("skin_protection", 0.65))
    if not 0 <= skin_protection <= 1:
        raise ValueError("skin_protection must be between 0 and 1")
    unknown_special = set(planned) - set(DEFAULT_GRADE)
    if unknown_special:
        raise ValueError(f"Unsupported designed grade keys: {sorted(unknown_special)}")
    if not isinstance(regions, dict):
        raise ValueError("grade.regions must be an object")
    unknown_regions = set(regions) - set(REGION_ORDER)
    if unknown_regions:
        raise ValueError(f"Unknown colour regions: {sorted(unknown_regions)}")
    needs_labels = bool(regions or subject_auto or skin_protection > 0)
    labels = np.zeros(rgb.shape[:2], np.uint8)
    backend = "not_requested"
    warnings: list[str] = []
    faces = 0
    pose = False
    if needs_labels:
        labels, backend, warnings, faces, pose = _person_labels(rgb, semantic)
    subject_offset = 0.0
    auto_report = None
    if subject_auto:
        target_region = str(subject_auto.get("target_region", "subject"))
        if target_region not in {"subject", "skin"}:
            raise ValueError("Subject auto exposure target_region must be subject or skin")
        mask = _region_mask(labels, target_region)
        lum = _luminance(rgb)
        if int(mask.sum()) >= 64:
            median = float(np.median(lum[mask]))
            basis = f"{target_region}_median"
        elif subject_auto.get("fallback") == "global":
            median = float(np.median(lum))
            basis = "global_fallback"
            warnings.append("Subject auto exposure used explicit global fallback because the requested region was unavailable")
        else:
            raise RuntimeError(f"Subject auto exposure cannot find {target_region}; use global auto exposure or an explicit fallback")
        target = float(subject_auto.get("target_median", 0))
        if median <= 0.005 or target <= 0:
            raise ValueError("Subject auto exposure requires positive measured and target medians")
        offset = np.log2(target / median) * float(subject_auto.get("strength", 0.65))
        subject_offset = float(np.clip(offset, float(subject_auto.get("min", -0.35)), float(subject_auto.get("max", 0.8))))
        planned["exposure"] = float(planned.get("exposure", 0)) + subject_offset
        auto_report = {"basis": basis, "measured_median": round(median, 6), "target_median": target, "offset_ev": round(subject_offset, 6)}
    result = apply_grade(rgb, planned)
    protection_report = {"amount": skin_protection, "status": "not_applicable"}
    if skin_protection > 0 and (faces or pose):
        skin_mask = _region_mask(labels, "skin")
        if int(skin_mask.sum()) >= 64:
            alpha = cv2.GaussianBlur(skin_mask.astype(np.float32), (0, 0), max(1.2, min(rgb.shape[:2]) / 500))
            alpha = np.clip(alpha * skin_protection * 0.35, 0, 1)[..., None]
            result = result * (1.0 - alpha) + rgb * alpha
            protection_report = {"amount": skin_protection, "status": "applied", "pixels": int(skin_mask.sum()), "max_original_blend": 0.35}
    region_reports = []
    applied_count = 0
    requested_count = 0
    for name in REGION_ORDER:
        if name not in regions:
            continue
        config = regions[name]
        if not isinstance(config, dict):
            raise ValueError(f"Region {name} must be an object")
        if config.get("enabled", True) is False:
            region_reports.append({"region": name, "status": "disabled"})
            continue
        requested_count += 1
        adjustments = {key: value for key, value in config.items() if key not in REGION_META}
        if not adjustments:
            raise ValueError(f"Region {name} has no executable adjustments")
        mask = _region_mask(labels, name)
        count = int(mask.sum())
        if count < 64:
            policy = str(config.get("on_missing", "report"))
            if policy == "error":
                raise RuntimeError(f"Requested colour region is empty: {name}")
            region_reports.append({"region": name, "status": "missing_reported", "pixels": count, "on_missing": policy})
            continue
        sigma = max(0.8, float(config.get("feather", max(1.2, min(rgb.shape[:2]) / 500))))
        alpha = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)
        alpha = np.clip(alpha, 0, 1)
        ys, xs = np.where(alpha > 0.002)
        pad = max(2, int(np.ceil(sigma * 3)))
        x0, x1 = max(0, int(xs.min()) - pad), min(rgb.shape[1], int(xs.max()) + pad + 1)
        y0, y1 = max(0, int(ys.min()) - pad), min(rgb.shape[0], int(ys.max()) + pad + 1)
        before_crop = result[y0:y1, x0:x1].copy()
        adjusted = apply_grade(before_crop, adjustments)
        a = alpha[y0:y1, x0:x1, None]
        result[y0:y1, x0:x1] = adjusted * a + before_crop * (1.0 - a)
        delta = float(np.abs(result[y0:y1, x0:x1] - before_crop)[a[..., 0] > 0.25].mean())
        region_reports.append({"region": name, "status": "applied", "pixels": count, "frame_ratio": round(count / mask.size, 6), "mean_abs_rgb_change": round(delta, 6), "adjustments": adjustments})
        applied_count += 1
    if requested_count and not applied_count:
        raise RuntimeError("None of the configured colour regions could be applied; use global grading or revise the scene analysis")
    report = {
        "backend": backend,
        "faces_detected": faces,
        "pose_detected": pose,
        "warnings": warnings,
        "subject_auto_exposure": auto_report,
        "skin_protection": protection_report,
        "applied_exposure": float(planned.get("exposure", 0)),
        "regions": region_reports,
        "regions_applied": applied_count,
        "regions_missing": sum(item["status"] == "missing_reported" for item in region_reports),
    }
    return np.clip(result, 0, 1).astype(np.float32), report


def _small(rgb: np.ndarray, max_side: int = 640) -> np.ndarray:
    h, w = rgb.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale >= 1:
        return rgb.astype(np.float32, copy=False)
    return cv2.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)


def evaluate_color_quality(before: np.ndarray, after: np.ndarray, config: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = {"max_highlight_clip_increase": 8.0, "max_saturation_drop_ratio": 0.30, **(config or {})}
    b = analyze_rgb(_small(before))
    a = analyze_rgb(_small(after))
    before_sat = float(b["saturation_mean"])
    after_sat = float(a["saturation_mean"])
    saturation_drop = max(0.0, (before_sat - after_sat) / max(before_sat, 0.001))
    highlight_increase = float(a["highlight_clip_pct"] - b["highlight_clip_pct"])
    checks = {
        "highlight_clip": bool(highlight_increase <= float(cfg["max_highlight_clip_increase"])),
        "saturation_volume": bool(saturation_drop <= float(cfg["max_saturation_drop_ratio"])),
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "thresholds": cfg,
        "highlight_clip_increase_pct": round(highlight_increase, 5),
        "saturation_drop_ratio": round(saturation_drop, 5),
        "before": {"luminance_median": b["luminance"]["50"], "highlight_clip_pct": b["highlight_clip_pct"], "shadow_clip_pct": b["shadow_clip_pct"], "saturation_mean": before_sat},
        "after": {"luminance_median": a["luminance"]["50"], "highlight_clip_pct": a["highlight_clip_pct"], "shadow_clip_pct": a["shadow_clip_pct"], "saturation_mean": after_sat},
    }


def small_render(rgb: np.ndarray, max_side: int = 320) -> np.ndarray:
    return np.ascontiguousarray(np.round(np.clip(_small(rgb, max_side), 0, 1) * 255).astype(np.uint8))


def distinctness_report(renders: dict[str, dict[str, np.ndarray]], config: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = {"enabled": True, "min_mean_delta_e": 1.8, "min_mean_abs_rgb": 0.008, **(config or {})}
    ids = list(renders)
    pairs = []
    if len(ids) < 2 or not cfg.get("enabled", True):
        return {"pass": True, "enabled": False, "pairs": []}
    for left, right in itertools.combinations(ids, 2):
        common = sorted(set(renders[left]) & set(renders[right]))
        if not common:
            raise ValueError("Schemes have no common representative renders")
        delta_es = []
        deltas = []
        for image_id in common:
            a, b = renders[left][image_id], renders[right][image_id]
            if a.shape != b.shape:
                raise ValueError("Preview render sizes differ")
            la = cv2.cvtColor(a, cv2.COLOR_RGB2LAB)
            lb = cv2.cvtColor(b, cv2.COLOR_RGB2LAB)
            delta_es.append(float(np.linalg.norm(la - lb, axis=2).mean()))
            deltas.append(float(np.abs(a.astype(np.float32) / 255 - b.astype(np.float32) / 255).mean()))
        mean_de = float(np.mean(delta_es))
        mean_rgb = float(np.mean(deltas))
        passed = mean_de >= float(cfg["min_mean_delta_e"]) or mean_rgb >= float(cfg["min_mean_abs_rgb"])
        pairs.append({"left": left, "right": right, "mean_delta_e": round(mean_de, 5), "mean_abs_rgb": round(mean_rgb, 6), "pass": passed, "per_image_delta_e": {image_id: round(value, 5) for image_id, value in zip(common, delta_es)}})
    return {"pass": all(item["pass"] for item in pairs), "enabled": True, "thresholds": cfg, "pairs": pairs}
