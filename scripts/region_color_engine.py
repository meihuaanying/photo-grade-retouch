#!/usr/bin/env python3
"""Semantic regional colour grading and objective preview quality checks.

Difference metrics use true CIEDE2000 (Delta E 00) computed on CIE L*a*b* (D65).
"""
from __future__ import annotations

import itertools
from typing import Any

import cv2
import numpy as np

from color_engine import DEFAULT_GRADE, GRADE_NUMERIC_RANGES, analyze_rgb, apply_grade, validate_grade_overrides

REGION_ORDER = ("background", "subject", "clothing", "hair", "skin")
REGION_META = {"enabled", "feather", "on_missing", "description"}
ON_MISSING_POLICIES = {"report", "error"}
REGION_ADJUST_KEYS = set(GRADE_NUMERIC_RANGES) - {"grain_seed"}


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


def validate_region_adjustments(name: str, config: Any) -> None:
    if not isinstance(config, dict):
        raise ValueError(f"Region {name} must be an object")
    unknown = set(config) - REGION_META - REGION_ADJUST_KEYS
    if unknown:
        raise ValueError(f"Unsupported keys for region {name}: {sorted(unknown)}")
    if "enabled" in config and not isinstance(config["enabled"], bool):
        raise ValueError(f"Region {name}.enabled must be true or false")
    if "feather" in config:
        feather = config["feather"]
        if isinstance(feather, bool) or not isinstance(feather, (int, float)) or not np.isfinite(feather) or not 0 <= float(feather) <= 200:
            raise ValueError(f"Region {name}.feather must be a number in [0, 200]")
    if "on_missing" in config and str(config["on_missing"]) not in ON_MISSING_POLICIES:
        raise ValueError(f"Region {name}.on_missing must be 'report' or 'error'")
    if "description" in config and not isinstance(config["description"], str):
        raise ValueError(f"Region {name}.description must be a string")
    adjustments = {key: value for key, value in config.items() if key in REGION_ADJUST_KEYS}
    for key, value in adjustments.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"Region {name}.{key} must be a finite number")
        low, high = GRADE_NUMERIC_RANGES[key]
        if not low <= float(value) <= high:
            raise ValueError(f"Region {name}.{key} out of range [{low}, {high}]: {value}")
    if config.get("enabled", True) is not False:
        if not adjustments or not any(abs(float(value)) > 0 for value in adjustments.values()):
            raise ValueError(f"Region {name} has no non-zero executable adjustments (all-zero adjustments are rejected)")


def apply_designed_grade(
    rgb: np.ndarray,
    planned_grade: dict[str, Any],
    semantic: str = "auto",
    region_masks: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply global + regional grade; never silently drops region or auto-exposure keys."""
    if semantic not in {"auto", "mediapipe"}:
        raise ValueError(f"Unsupported production semantic backend: {semantic!r} (allowed: auto, mediapipe)")
    validate_grade_overrides(planned_grade, allow_designed=True, allow_internal=True)
    planned = dict(planned_grade or {})
    regions = planned.pop("regions", {}) or {}
    subject_auto = planned.pop("_subject_exposure", None)
    explicit_skin_protection = "skin_protection" in planned and float(planned["skin_protection"]) > 0
    skin_protection = float(planned.pop("skin_protection", 0.65))
    external_masks = {k: np.asarray(v, dtype=np.float32) for k, v in (region_masks or {}).items()}
    unknown_external = set(external_masks) - set(REGION_ORDER)
    if unknown_external:
        raise ValueError(f"Unknown external region mask names: {sorted(unknown_external)}")
    for key, value in external_masks.items():
        if value.shape != rgb.shape[:2]:
            raise ValueError(f"External region mask {key} shape {value.shape} does not match image {rgb.shape[:2]}")

    for name, config in regions.items():
        validate_region_adjustments(name, config)
    needs_labels = bool(regions or subject_auto or explicit_skin_protection) and not all(name in external_masks for name in regions)
    labels = np.zeros(rgb.shape[:2], np.uint8)
    backend = "not_requested"
    warnings: list[str] = []
    faces = 0
    pose = False
    if needs_labels:
        labels, backend, warnings, faces, pose = _person_labels(rgb, semantic)
    person_present = bool(faces or pose or int((labels != 0).sum()) > 0)

    subject_offset = 0.0
    auto_report = None
    if subject_auto:
        target_region = str(subject_auto.get("target_region", "subject"))
        if target_region not in {"subject", "skin"}:
            raise ValueError("Subject auto exposure target_region must be subject or skin")
        if target_region in external_masks:
            mask = external_masks[target_region] > 0.5
        else:
            mask = _region_mask(labels, target_region) if person_present else np.zeros(rgb.shape[:2], bool)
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
    if skin_protection > 0 and (faces or pose) and backend != "not_requested":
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
        if config.get("enabled", True) is False:
            region_reports.append({"region": name, "status": "disabled"})
            continue
        requested_count += 1
        adjustments = {key: value for key, value in config.items() if key in REGION_ADJUST_KEYS}
        policy = str(config.get("on_missing", "report"))

        mask_source = "person_segmentation"
        scope = "semantic_person_region"
        if name in external_masks:
            alpha = np.clip(external_masks[name], 0.0, 1.0)
            count = int((alpha > 0.5).sum())
            mask_source = "reviewed_external_mask"
            scope = "reviewed_external_mask"
        elif not person_present:
            if name == "background" and "subject" in external_masks:
                alpha = 1.0 - np.clip(external_masks["subject"], 0.0, 1.0)
                count = int((alpha > 0.5).sum())
                scope = "outside_external_subject_mask"
            elif name == "background":
                alpha = np.ones(rgb.shape[:2], dtype=np.float32)
                count = int(alpha.size)
                scope = "full_frame_no_person_detected"
            else:
                alpha = np.zeros(rgb.shape[:2], dtype=np.float32)
                count = 0
        else:
            mask = _region_mask(labels, name)
            sigma = max(0.8, float(config.get("feather", max(1.2, min(rgb.shape[:2]) / 500))))
            alpha = np.clip(cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma), 0.0, 1.0)
            count = int(mask.sum())

        if count < 64:
            if policy == "error":
                raise RuntimeError(f"Requested colour region is empty or unavailable: {name} (scope={scope})")
            region_reports.append({
                "region": name,
                "status": "missing_reported",
                "pixels": count,
                "on_missing": policy,
                "scope": scope,
                "mask_source": mask_source if name in external_masks else ("none" if not person_present else mask_source),
            })
            continue

        sigma = max(0.0, float(config.get("feather", 0.0)))
        if sigma > 0 and name in external_masks:
            alpha = np.clip(cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), sigma), 0.0, 1.0)
        ys, xs = np.where(alpha > 0.002)
        if len(xs) == 0:
            region_reports.append({"region": name, "status": "missing_reported", "pixels": count, "on_missing": policy, "scope": scope})
            continue
        pad = max(2, int(np.ceil(max(0.8, sigma) * 3)))
        x0, x1 = max(0, int(xs.min()) - pad), min(rgb.shape[1], int(xs.max()) + pad + 1)
        y0, y1 = max(0, int(ys.min()) - pad), min(rgb.shape[0], int(ys.max()) + pad + 1)
        before_crop = result[y0:y1, x0:x1].copy()
        adjusted = apply_grade(before_crop, adjustments)
        a = alpha[y0:y1, x0:x1, None]
        result[y0:y1, x0:x1] = adjusted * a + before_crop * (1.0 - a)
        active = a[..., 0] > 0.25
        delta = float(np.abs(result[y0:y1, x0:x1] - before_crop)[active].mean()) if active.any() else 0.0
        region_reports.append({
            "region": name,
            "status": "applied",
            "pixels": count,
            "frame_ratio": round(count / alpha.size, 6),
            "mean_abs_rgb_change": round(delta, 6),
            "adjustments": adjustments,
            "scope": scope,
            "mask_source": "reviewed_external_mask" if name in external_masks else "person_segmentation",
        })
        applied_count += 1
    if requested_count and not applied_count:
        raise RuntimeError("None of the configured colour regions could be applied; use global grading or revise the scene analysis")
    report = {
        "backend": backend,
        "person_present": person_present,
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
    arr = np.asarray(rgb)
    if arr.dtype == np.uint8:
        arr = arr.astype(np.float32) / 255.0
    else:
        arr = np.clip(arr.astype(np.float32), 0.0, 1.0)
    h, w = arr.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale >= 1:
        return arr
    return cv2.resize(arr, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB in [0, 1] (H, W, 3) to CIE L*a*b* (D65) without extra dependencies."""
    arr = np.asarray(rgb, dtype=np.float32)
    linear = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
    matrix = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ], dtype=np.float32)
    xyz = linear @ matrix.T
    xyz = xyz / np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    delta = 6.0 / 29.0
    f = np.where(xyz > delta ** 3, np.cbrt(np.maximum(xyz, 0)), xyz / (3 * delta * delta) + 4.0 / 29.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1).astype(np.float64)


def delta_e_2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Vectorized CIEDE2000 colour-difference formula (Sharma, Wu, Dalal 2005)."""
    lab1 = np.asarray(lab1, dtype=np.float64)
    lab2 = np.asarray(lab2, dtype=np.float64)
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    Cbar = (C1 + C2) * 0.5
    Cbar7 = np.power(Cbar, 7)
    G = 0.5 * (1.0 - np.sqrt(Cbar7 / (Cbar7 + 25.0 ** 7)))

    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.hypot(a1p, b1)
    C2p = np.hypot(a2p, b2)

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    dLp = L2 - L1
    dCp = C2p - C1p

    dh = h2p - h1p
    dh = np.where(dh > 180.0, dh - 360.0, np.where(dh < -180.0, dh + 360.0, dh))
    dh = np.where((C1p * C2p) == 0.0, 0.0, dh)
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh * 0.5))

    Lbarp = (L1 + L2) * 0.5
    Cbarp = (C1p + C2p) * 0.5
    hsum = h1p + h2p
    hdiff = np.abs(h1p - h2p)
    hbarp = np.where(C1p * C2p == 0.0, hsum, np.where(hdiff <= 180.0, hsum * 0.5, np.where(hsum < 360.0, (hsum + 360.0) * 0.5, (hsum - 360.0) * 0.5)))

    T = (
        1.0
        - 0.17 * np.cos(np.radians(hbarp - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * hbarp))
        + 0.32 * np.cos(np.radians(3.0 * hbarp + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * hbarp - 63.0))
    )
    dtheta = 30.0 * np.exp(-((hbarp - 275.0) / 25.0) ** 2)
    Cbarp7 = np.power(Cbarp, 7)
    Rc = 2.0 * np.sqrt(Cbarp7 / (Cbarp7 + 25.0 ** 7))
    Sl = 1.0 + (0.015 * (Lbarp - 50.0) ** 2) / np.sqrt(20.0 + (Lbarp - 50.0) ** 2)
    Sc = 1.0 + 0.045 * Cbarp
    Sh = 1.0 + 0.015 * Cbarp * T
    Rt = -np.sin(np.radians(2.0 * dtheta)) * Rc

    term_l = dLp / Sl
    term_c = dCp / Sc
    term_h = dHp / Sh
    return np.sqrt(term_l * term_l + term_c * term_c + term_h * term_h + Rt * term_c * term_h)


def mean_delta_e_2000(before: np.ndarray, after: np.ndarray) -> float:
    lab_a = rgb_to_lab(_small(before, 320))
    lab_b = rgb_to_lab(_small(after, 320))
    return float(np.mean(delta_e_2000(lab_a, lab_b)))


def evaluate_color_quality(before: np.ndarray, after: np.ndarray, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Hard quality gate on tonal clipping and saturation volume.

    Thresholds can only be TIGHTENED relative to safe defaults; relaxing them or passing unknown keys fails.
    """
    config = config or {}
    allowed = {"max_highlight_clip_increase", "max_saturation_drop_ratio", "max_shadow_clip_increase"}
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"Unsupported color_quality keys: {sorted(unknown)} (never relax gates via unknown keys)")
    defaults = {"max_highlight_clip_increase": 8.0, "max_saturation_drop_ratio": 0.30, "max_shadow_clip_increase": 5.0}
    limits = {"max_highlight_clip_increase": (0.0, 8.0), "max_saturation_drop_ratio": (0.0, 0.30), "max_shadow_clip_increase": (0.0, 5.0)}
    cfg: dict[str, float] = {}
    for key, default in defaults.items():
        value = config.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"color_quality.{key} must be a finite number")
        low, high = limits[key]
        if not low <= float(value) <= high:
            raise ValueError(f"color_quality.{key}={value} is outside tighten-only bounds [{low}, {high}]")
        cfg[key] = float(value)

    b = analyze_rgb(_small(before))
    a = analyze_rgb(_small(after))
    before_sat = float(b["saturation_mean"])
    after_sat = float(a["saturation_mean"])
    saturation_drop = max(0.0, (before_sat - after_sat) / max(before_sat, 0.001))
    highlight_increase = float(a["highlight_clip_pct"] - b["highlight_clip_pct"])
    shadow_increase = float(a["shadow_clip_pct"] - b["shadow_clip_pct"])
    checks = {
        "highlight_clip": bool(highlight_increase <= cfg["max_highlight_clip_increase"]),
        "shadow_clip": bool(shadow_increase <= cfg["max_shadow_clip_increase"]),
        "saturation_volume": bool(saturation_drop <= cfg["max_saturation_drop_ratio"]),
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "thresholds": cfg,
        "highlight_clip_increase_pct": round(highlight_increase, 5),
        "shadow_clip_increase_pct": round(shadow_increase, 5),
        "saturation_drop_ratio": round(saturation_drop, 5),
        "before": {"luminance_median": b["luminance"]["50"], "highlight_clip_pct": b["highlight_clip_pct"], "shadow_clip_pct": b["shadow_clip_pct"], "saturation_mean": before_sat},
        "after": {"luminance_median": a["luminance"]["50"], "highlight_clip_pct": a["highlight_clip_pct"], "shadow_clip_pct": a["shadow_clip_pct"], "saturation_mean": after_sat},
    }


def evaluate_grade_change(pre_grade: np.ndarray, graded: np.ndarray, min_delta_e00: float = 0.8) -> dict[str, Any]:
    """Gate proving a scheme actually changed tone/colour (empty grade or grain-only fails)."""
    mean_de = mean_delta_e_2000(pre_grade, graded)
    b_lum = analyze_rgb(_small(pre_grade, 320))["luminance"]
    a_lum = analyze_rgb(_small(graded, 320))["luminance"]
    median_shift = abs(float(a_lum["50"]) - float(b_lum["50"]))
    p25_shift = abs(float(a_lum["25"]) - float(b_lum["25"]))
    p75_shift = abs(float(a_lum["75"]) - float(b_lum["75"]))
    passed = bool(mean_de >= min_delta_e00)
    return {
        "pass": passed,
        "mean_delta_e00": round(mean_de, 5),
        "min_required_delta_e00": float(min_delta_e00),
        "luminance_median_shift": round(median_shift, 5),
        "luminance_p25_shift": round(p25_shift, 5),
        "luminance_p75_shift": round(p75_shift, 5),
    }


def small_render(rgb: np.ndarray, max_side: int = 320) -> np.ndarray:
    return np.ascontiguousarray(np.round(np.clip(_small(rgb, max_side), 0, 1) * 255).astype(np.uint8))


def distinctness_report(renders: dict[str, dict[str, Any]], config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Pairwise scheme difference using mean Delta E 00 and per-scene minimum Delta E 00.

    Both thresholds are AND-required: a scheme set that differs on one scene but is identical on others fails.
    Threshold overrides can only tighten (raise) the minimum required differences.
    """
    config = config or {}
    if "enabled" in config and not config["enabled"]:
        raise ValueError("distinctness.enabled=false is forbidden; proposals must be genuinely distinct")
    unknown = set(config) - {"min_mean_delta_e", "min_scene_delta_e"}
    if unknown:
        raise ValueError(f"Unsupported distinctness keys: {sorted(unknown)}")
    floors = {"min_mean_delta_e": 3.0, "min_scene_delta_e": 1.5}
    hard_min = {"min_mean_delta_e": 2.0, "min_scene_delta_e": 1.0}
    cfg: dict[str, float] = {}
    for key, default in floors.items():
        value = config.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"distinctness.{key} must be a finite number")
        if float(value) < hard_min[key]:
            raise ValueError(f"distinctness.{key}={value} cannot be lowered below {hard_min[key]}")
        cfg[key] = float(value)

    ids = list(renders)
    pairs = []
    if len(ids) < 2:
        return {"pass": False, "enabled": True, "metric": "CIEDE2000", "reason": "fewer_than_two_schemes", "thresholds": cfg, "pairs": []}
    for left, right in itertools.combinations(ids, 2):
        common = sorted(set(renders[left]) & set(renders[right]))
        if not common:
            raise ValueError("Schemes have no common representative renders")
        delta_es = []
        deltas = []
        for image_id in common:
            a = renders[left][image_id]
            b = renders[right][image_id]
            if isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.shape != b.shape:
                raise ValueError("Preview render sizes differ")
            la = rgb_to_lab(_small(a, 320))
            lb = rgb_to_lab(_small(b, 320))
            delta_es.append(float(np.mean(delta_e_2000(la, lb))))
            fa = _small(a, 320)
            fb = _small(b, 320)
            deltas.append(float(np.abs(fa - fb).mean()))
        mean_de = float(np.mean(delta_es))
        min_scene_de = float(np.min(delta_es))
        mean_rgb = float(np.mean(deltas))
        passed = bool(mean_de >= cfg["min_mean_delta_e"] and min_scene_de >= cfg["min_scene_delta_e"])
        pairs.append({
            "left": left,
            "right": right,
            "mean_delta_e00": round(mean_de, 5),
            "min_scene_delta_e00": round(min_scene_de, 5),
            "mean_abs_rgb": round(mean_rgb, 6),
            "pass": passed,
            "per_image_delta_e00": {image_id: round(value, 5) for image_id, value in zip(common, delta_es)},
        })
    return {
        "pass": all(item["pass"] for item in pairs),
        "enabled": True,
        "metric": "CIEDE2000",
        "thresholds": cfg,
        "pairs": pairs,
    }
