#!/usr/bin/env python3
"""Deterministic, non-destructive RGB analysis and color grading."""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

try:
    import tifffile
except ImportError:  # Optional until a 16-bit TIFF is requested.
    tifffile = None

RAW_EXTENSIONS = {".dng", ".cr2", ".cr3", ".nef", ".nrw", ".arw", ".srf", ".sr2", ".raf", ".rw2", ".orf", ".pef", ".srw", ".x3f", ".rwl", ".iiq"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"} | RAW_EXTENSIONS

DEFAULT_GRADE: dict[str, Any] = {
    "exposure": 0.0,
    "temperature": 0.0,
    "tint": 0.0,
    "contrast": 0.0,
    "highlights": 0.0,
    "shadows": 0.0,
    "whites": 0.0,
    "blacks": 0.0,
    "vibrance": 0.0,
    "saturation": 0.0,
    "clarity": 0.0,
    "fade": 0.0,
    "grain": 0.0,
    "grain_seed": 42,
    "split_tone": {"shadows": "#000000", "highlights": "#000000", "strength": 0.0},
    "hsl": {},
}
HSL_CENTERS = {"red": 0.0, "orange": 0.075, "yellow": 0.16, "green": 0.34, "cyan": 0.52, "blue": 0.64, "purple": 0.78, "magenta": 0.9}


def _apply_orientation(arr: np.ndarray, orientation: int) -> np.ndarray:
    mapping = {
        1: lambda a: a,
        2: lambda a: np.fliplr(a),
        3: lambda a: np.flipud(np.fliplr(a)),
        4: lambda a: np.flipud(a),
        5: lambda a: np.transpose(a, (1, 0, 2)),
        6: lambda a: np.rot90(a, k=3, axes=(0, 1)),
        7: lambda a: np.rot90(np.transpose(a, (1, 0, 2)), k=2, axes=(0, 1)),
        8: lambda a: np.rot90(a, k=1, axes=(0, 1)),
    }
    func = mapping.get(int(orientation), mapping[1])
    return np.ascontiguousarray(func(arr))


def _independent_exif(im: Image.Image) -> Image.Exif:
    exif = Image.Exif()
    raw = im.getexif().tobytes()
    if raw:
        exif.load(raw)
    exif[274] = 1
    return exif



GRADE_NUMERIC_RANGES: dict[str, tuple[float, float]] = {
    "exposure": (-3.0, 3.0),
    "temperature": (-100.0, 100.0),
    "tint": (-100.0, 100.0),
    "contrast": (-100.0, 100.0),
    "highlights": (-100.0, 100.0),
    "shadows": (-100.0, 100.0),
    "whites": (-100.0, 100.0),
    "blacks": (-100.0, 100.0),
    "vibrance": (-100.0, 100.0),
    "saturation": (-100.0, 100.0),
    "clarity": (-100.0, 100.0),
    "fade": (0.0, 100.0),
    "grain": (0.0, 100.0),
}
_HSL_KEYS = set(HSL_CENTERS) | {"aqua"}
_HEX_RE = re.compile(r"^#?[0-9a-fA-F]{6}$")


def _finite_number(value: Any, label: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{label} must be a finite number")
    number = float(value)
    if not low <= number <= high:
        raise ValueError(f"{label}={value} is outside allowed range [{low}, {high}]")
    return number


def _adjustments_effective(adjustments: dict[str, Any]) -> bool:
    for key, value in adjustments.items():
        if key not in GRADE_NUMERIC_RANGES or key == "grain":
            continue
        number = float(value)
        if key == "exposure" and abs(number) >= 0.02:
            return True
        if key == "fade" and abs(number) >= 3.0:
            return True
        if key not in {"exposure", "fade"} and abs(number) >= 1.0:
            return True
    split = adjustments.get("split_tone") if isinstance(adjustments.get("split_tone"), dict) else None
    if split:
        strength = float(split.get("strength", 0) or 0)
        s_hex = str(split.get("shadows", "#000000")).lstrip("#")
        h_hex = str(split.get("highlights", "#000000")).lstrip("#")
        non_black = any(int(h, 16) > 12 for h in (s_hex[0:2], s_hex[2:4], s_hex[4:6], h_hex[0:2], h_hex[2:4], h_hex[4:6]))
        if strength >= 2.0 and non_black:
            return True
    hsl = adjustments.get("hsl") if isinstance(adjustments.get("hsl"), dict) else {}
    for sub in hsl.values():
        if isinstance(sub, dict) and (
            abs(float(sub.get("hue", 0) or 0)) >= 2.0
            or abs(float(sub.get("saturation", 0) or 0)) >= 2.0
            or abs(float(sub.get("luminance", 0) or 0)) >= 2.0
        ):
            return True
    return False


def validate_grade_overrides(
    grade: dict[str, Any] | None,
    *,
    allow_designed: bool = True,
    allow_internal: bool = False,
    validate_regions: bool = True,
) -> None:
    """Strict key/type/range validation for a grade dictionary (never silently ignores typos)."""
    if grade is None:
        return
    if not isinstance(grade, dict):
        raise ValueError("grade must be an object")
    extra_allowed = {"skin_protection", "regions"} if allow_designed else set()
    if allow_internal:
        extra_allowed.add("_subject_exposure")
    allowed = set(DEFAULT_GRADE) | extra_allowed
    unknown = set(grade) - allowed
    if unknown:
        raise ValueError(f"Unsupported grade keys: {sorted(unknown)} (check spelling; internal keys like _subject_exposure cannot be set directly)")
    for key, value in grade.items():
        if key in GRADE_NUMERIC_RANGES:
            low, high = GRADE_NUMERIC_RANGES[key]
            _finite_number(value, f"grade.{key}", low, high)
        elif key == "grain_seed":
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 2147483647:
                raise ValueError("grade.grain_seed must be an integer in [0, 2147483647]")
        elif key == "split_tone":
            if not isinstance(value, dict) or set(value) - {"shadows", "highlights", "strength"}:
                raise ValueError("grade.split_tone accepts only shadows, highlights and strength")
            for color_key in ("shadows", "highlights"):
                if color_key in value and (not isinstance(value[color_key], str) or not _HEX_RE.match(value[color_key])):
                    raise ValueError(f"grade.split_tone.{color_key} must be a #rrggbb hex color")
            if "strength" in value:
                _finite_number(value["strength"], "grade.split_tone.strength", 0, 100)
        elif key == "hsl":
            if not isinstance(value, dict):
                raise ValueError("grade.hsl must be an object")
            for color, adjustments in value.items():
                if color not in _HSL_KEYS:
                    raise ValueError(f"Unsupported HSL color: {color}")
                if not isinstance(adjustments, dict) or set(adjustments) - {"hue", "saturation", "luminance"}:
                    raise ValueError(f"HSL {color} accepts only hue, saturation, luminance")
                for sub_key, sub_val in adjustments.items():
                    _finite_number(sub_val, f"grade.hsl.{color}.{sub_key}", -100, 100)
        elif key == "skin_protection":
            _finite_number(value, "grade.skin_protection", 0, 1)
        elif key == "_subject_exposure":
            if not isinstance(value, dict) or not value:
                raise ValueError("_subject_exposure must be a non-empty object when internal override is used")
        elif key == "regions":
            if not isinstance(value, dict):
                raise ValueError("grade.regions must be an object")
            if validate_regions:
                from region_color_engine import REGION_ORDER, validate_region_adjustments
                for region_name, spec in value.items():
                    if region_name not in REGION_ORDER:
                        raise ValueError(f"Unknown colour region: {region_name}")
                    validate_region_adjustments(region_name, spec)


def grade_has_effective_adjustment(grade: dict[str, Any] | None, auto_exposure: dict[str, Any] | None = None) -> bool:
    """Return True only when tone/colour actually changes (grain-only or empty grade is False)."""
    grade = grade or {}
    if _adjustments_effective(grade):
        return True
    for region_spec in (grade.get("regions") or {}).values():
        if isinstance(region_spec, dict) and region_spec.get("enabled", True) is not False and _adjustments_effective(region_spec):
            return True
    for auto in (auto_exposure, grade.get("_subject_exposure")):
        if isinstance(auto, dict) and float(auto.get("target_median", 0) or 0) > 0 and float(auto.get("strength", 0) or 0) > 0:
            return True
    return False



def read_rgb(path: str | Path, max_side: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Read an image as float32 RGB in [0,1], respecting EXIF orientation for both JPEG/PNG and TIFF."""
    path = Path(path)
    if path.suffix.lower() in RAW_EXTENSIONS:
        raise ValueError(f"Decode RAW with darktable first: {path}")
    metadata: dict[str, Any] = {"source": str(path), "exif": None, "icc": None}
    if path.suffix.lower() in {".tif", ".tiff"} and tifffile is not None:
        data = tifffile.imread(path)
        if data.ndim == 3 and data.shape[0] in (3, 4) and data.shape[-1] not in (3, 4):
            data = np.moveaxis(data, 0, -1)
        if data.ndim == 2:
            data = np.repeat(data[..., None], 3, axis=2)
        if data.shape[-1] == 4:
            data = data[..., :3]
        if data.dtype == np.uint16:
            arr = data.astype(np.float32) / 65535.0
        elif data.dtype == np.uint8:
            arr = data.astype(np.float32) / 255.0
        else:
            arr = np.clip(data.astype(np.float32), 0, 1)
        with Image.open(path) as im:
            metadata["icc"] = im.info.get("icc_profile")
            exif = _independent_exif(im)
            orientation = 1
            if 274 in im.getexif():
                orientation = int(im.getexif().get(274) or 1)
            elif hasattr(im, "tag_v2") and 274 in im.tag_v2:
                raw_val = im.tag_v2[274]
                orientation = int(raw_val[0] if isinstance(raw_val, (tuple, list)) else raw_val)
        if orientation not in range(1, 9):
            orientation = 1
        arr = _apply_orientation(arr, orientation)
        exif[274] = 1
        metadata["exif"] = exif
    else:
        with Image.open(path) as im:
            metadata["icc"] = im.info.get("icc_profile")
            exif = _independent_exif(im)
            im = ImageOps.exif_transpose(im).convert("RGB")
            metadata["exif"] = exif
            arr = np.asarray(im, dtype=np.float32) / 255.0
    if max_side and max(arr.shape[:2]) > max_side:
        scale = max_side / max(arr.shape[:2])
        arr = cv2.resize(arr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(arr, dtype=np.float32), metadata


def save_rgb(path: str | Path, arr: np.ndarray, metadata: dict[str, Any] | None = None, quality: int = 95, depth: int = 8) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(arr, 0, 1)
    metadata = metadata or {}
    if path.suffix.lower() in {".tif", ".tiff"} and depth == 16:
        if tifffile is None:
            raise RuntimeError("tifffile is required for 16-bit TIFF output (pip install tifffile)")
        tifffile.imwrite(path, np.round(arr * 65535).astype(np.uint16), photometric="rgb", compression="deflate", metadata=None)
        return
    im = Image.fromarray(np.round(arr * 255).astype(np.uint8), "RGB")
    kwargs: dict[str, Any] = {}
    if metadata.get("icc"):
        kwargs["icc_profile"] = metadata["icc"]
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        kwargs.update(quality=quality, subsampling=0, optimize=True)
        if metadata.get("exif") is not None:
            exif = Image.Exif()
            exif.load(metadata["exif"].tobytes())
            exif[274] = 1
            kwargs["exif"] = exif.tobytes()
    elif path.suffix.lower() == ".png":
        kwargs.update(optimize=True)
    im.save(path, **kwargs)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0, 1)
    return t * t * (3 - 2 * t)


def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.maximum(x, 0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)


def _hex_rgb(value: str) -> np.ndarray:
    value = value.lstrip("#")
    if len(value) != 6:
        raise ValueError(f"Invalid RGB hex: {value}")
    return np.array([int(value[i:i + 2], 16) / 255 for i in (0, 2, 4)], dtype=np.float32)


def merged_grade(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    overrides = overrides or {}
    unknown = set(overrides) - set(DEFAULT_GRADE)
    if unknown:
        raise ValueError(f"Unsupported grade keys: {sorted(unknown)}")
    result = dict(DEFAULT_GRADE)
    result["split_tone"] = dict(DEFAULT_GRADE["split_tone"])
    result["hsl"] = {}
    for key, value in overrides.items():
        if key == "hsl":
            if not isinstance(value, dict):
                raise ValueError("hsl must be an object")
            for color, adjustments in value.items():
                color = "cyan" if color == "aqua" else color
                if color not in HSL_CENTERS:
                    raise ValueError(f"Unsupported HSL range: {color}")
                if not isinstance(adjustments, dict):
                    raise ValueError(f"HSL {color} must be an object")
                unknown_hsl = set(adjustments) - {"hue", "saturation", "luminance"}
                if unknown_hsl:
                    raise ValueError(f"Unsupported HSL keys for {color}: {sorted(unknown_hsl)}")
                result[key].setdefault(color, {}).update(adjustments)
        elif key == "split_tone":
            if not isinstance(value, dict) or set(value) - {"shadows", "highlights", "strength"}:
                raise ValueError("split_tone accepts only shadows, highlights and strength")
            result[key].update(value)
        else:
            result[key] = value
    return result


def apply_grade(rgb: np.ndarray, overrides: dict[str, Any] | None = None) -> np.ndarray:
    """Apply a bounded, photographer-style grade. Units match common RAW editors."""
    g = merged_grade(overrides)
    src = np.clip(rgb.astype(np.float32), 0, 1)
    linear = _srgb_to_linear(src)
    temp = float(np.clip(g["temperature"], -100, 100))
    tint = float(np.clip(g["tint"], -100, 100))
    wb = np.array([1 + temp * 0.0035 + tint * 0.0007, 1 - tint * 0.0025, 1 - temp * 0.003 + tint * 0.0007], dtype=np.float32)
    wb /= max(float(np.mean(wb)), 1e-6)
    linear *= wb
    linear *= float(2 ** np.clip(g["exposure"], -3, 3))
    arr = np.clip(_linear_to_srgb(linear), 0, 1)
    lum = np.sum(arr * np.array([0.2126, 0.7152, 0.0722], dtype=np.float32), axis=2, keepdims=True)

    shadows = float(np.clip(g["shadows"], -100, 100)) / 100
    highlights = float(np.clip(g["highlights"], -100, 100)) / 100
    sw = 1 - _smoothstep(0.05, 0.62, lum)
    hw = _smoothstep(0.38, 0.98, lum)
    arr += shadows * 0.32 * sw * (1 - arr)
    arr += highlights * 0.30 * hw * np.where(highlights >= 0, 1 - arr, arr)

    whites = float(np.clip(g["whites"], -100, 100)) / 100
    blacks = float(np.clip(g["blacks"], -100, 100)) / 100
    arr += whites * 0.14 * _smoothstep(0.55, 1.0, lum) * (1 - arr if whites >= 0 else arr)
    arr += blacks * 0.14 * (1 - _smoothstep(0, 0.45, lum)) * (1 - arr if blacks >= 0 else arr)

    contrast = 1 + float(np.clip(g["contrast"], -100, 100)) / 100 * 0.55
    arr = (arr - 0.46) * contrast + 0.46
    fade = float(np.clip(g["fade"], 0, 100)) / 100
    arr = arr * (1 - 0.16 * fade) + 0.035 * fade
    arr = np.clip(arr, 0, 1)

    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    sat = hsv[..., 1]
    vibrance = float(np.clip(g["vibrance"], -100, 100)) / 100
    saturation = float(np.clip(g["saturation"], -100, 100)) / 100
    sat_multiplier = np.clip(1 + vibrance * (1 - sat) + saturation, 0, 2.5)
    hsv[..., 1] = np.clip(sat * sat_multiplier, 0, 1)
    arr = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    for color, adjustments in (g.get("hsl") or {}).items():
        if color not in HSL_CENTERS:
            raise ValueError(f"Unsupported HSL range: {color}")
        hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
        # OpenCV uses a 0..360 hue range for float32 HSV images.
        hue = hsv[..., 0] / 360.0
        distance = np.abs((hue - HSL_CENTERS[color] + 0.5) % 1 - 0.5)
        mask = np.clip(1 - distance / 0.10, 0, 1) * np.clip(hsv[..., 1] * 2, 0, 1)
        hsv[..., 0] = np.mod(hsv[..., 0] + mask * float(adjustments.get("hue", 0)) * 0.36, 360)
        hsv[..., 1] = np.clip(hsv[..., 1] * (1 + mask * float(adjustments.get("saturation", 0)) / 100), 0, 1)
        hsv[..., 2] = np.clip(hsv[..., 2] * (1 + mask * float(adjustments.get("luminance", 0)) / 150), 0, 1)
        arr = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    split = g.get("split_tone") or {}
    strength = float(np.clip(split.get("strength", 0), 0, 100)) / 100
    if strength:
        lum = np.sum(arr * np.array([0.2126, 0.7152, 0.0722], dtype=np.float32), axis=2, keepdims=True)
        shadow_color = _hex_rgb(split.get("shadows", "#000000"))
        highlight_color = _hex_rgb(split.get("highlights", "#000000"))
        arr = arr * (1 - strength * 0.22) + strength * 0.22 * ((1 - lum) * shadow_color + lum * highlight_color + arr * 0.55)

    clarity = float(np.clip(g["clarity"], -100, 100)) / 100
    if clarity:
        base = cv2.GaussianBlur(arr, (0, 0), sigmaX=max(1.0, min(arr.shape[:2]) / 250))
        arr = np.clip(arr + clarity * 0.32 * (arr - base), 0, 1)

    grain = float(np.clip(g["grain"], 0, 100)) / 100
    if grain:
        rng = np.random.default_rng(int(g.get("grain_seed", 42)))
        noise = rng.normal(0, grain * 0.018, arr.shape[:2]).astype(np.float32)[..., None]
        arr = np.clip(arr + noise * (0.35 + 0.65 * (1 - lum)), 0, 1)
    return np.ascontiguousarray(np.clip(arr, 0, 1), dtype=np.float32)


def analyze_rgb(rgb: np.ndarray) -> dict[str, Any]:
    sample = rgb
    if max(sample.shape[:2]) > 1200:
        scale = 1200 / max(sample.shape[:2])
        sample = cv2.resize(sample, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    lum = np.sum(sample * np.array([0.2126, 0.7152, 0.0722], dtype=np.float32), axis=2)
    hsv = cv2.cvtColor(sample, cv2.COLOR_RGB2HSV)
    gray = np.round(lum * 255).astype(np.uint8)
    ycrcb = cv2.cvtColor(sample, cv2.COLOR_RGB2YCrCb)
    skin = ((ycrcb[..., 1] >= 0.52) & (ycrcb[..., 1] <= 0.72) & (ycrcb[..., 2] >= 0.32) & (ycrcb[..., 2] <= 0.58) & (hsv[..., 1] > 0.08) & (lum > 0.12))
    percentiles = np.percentile(lum, [1, 5, 25, 50, 75, 95, 99])
    mean_rgb = sample.reshape(-1, 3).mean(axis=0)
    gray_cast = mean_rgb / max(float(mean_rgb.mean()), 1e-6)
    result: dict[str, Any] = {
        "width": int(rgb.shape[1]), "height": int(rgb.shape[0]),
        "luminance": {str(p): round(float(v), 5) for p, v in zip([1, 5, 25, 50, 75, 95, 99], percentiles)},
        "luminance_mean": round(float(lum.mean()), 5),
        "luminance_std": round(float(lum.std()), 5),
        "shadow_clip_pct": round(float((lum < 0.015).mean() * 100), 4),
        "highlight_clip_pct": round(float((lum > 0.985).mean() * 100), 4),
        "saturation_mean": round(float(hsv[..., 1].mean()), 5),
        "sharpness_laplacian": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 3),
        "mean_rgb": [round(float(v), 5) for v in mean_rgb],
        "gray_cast_rgb": [round(float(v), 5) for v in gray_cast],
        "skin_candidate_pct": round(float(skin.mean() * 100), 4),
    }
    if skin.any():
        lab = cv2.cvtColor(sample, cv2.COLOR_RGB2LAB)
        result["skin_lab_mean"] = [round(float(v), 4) for v in lab[skin].mean(axis=0)]
    return result


def palette_rgb(rgb: np.ndarray, count: int = 6) -> list[dict[str, Any]]:
    sample = cv2.resize(rgb, (160, max(1, round(160 * rgb.shape[0] / rgb.shape[1]))), interpolation=cv2.INTER_AREA)
    pixels = (sample.reshape(-1, 3) * 255).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.5)
    _, labels, centers = cv2.kmeans(pixels, count, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.ravel(), minlength=count)
    order = np.argsort(-counts)
    result = []
    for idx in order:
        c = np.clip(centers[idx], 0, 255).astype(int)
        result.append({"hex": "#%02X%02X%02X" % tuple(c), "weight": round(float(counts[idx] / counts.sum()), 4)})
    return result


def suggest_scheme(metrics: dict[str, Any], style: str = "natural") -> dict[str, Any]:
    median = metrics.get("luminance", {}).get("50", 0.45)
    exposure = float(np.clip(math.log2(0.48 / max(median, 0.04)), -0.65, 0.65))
    shadows = 18 if metrics.get("luminance", {}).get("5", 0.1) < 0.07 else 6
    highlights = -18 if metrics.get("luminance", {}).get("95", 0.9) > 0.94 else -6
    if style == "fresh":
        return merged_grade({"exposure": exposure + 0.18, "temperature": 3, "contrast": -9, "highlights": highlights - 8, "shadows": shadows + 18, "whites": 8, "vibrance": 5, "saturation": -3, "clarity": -3})
    if style == "film":
        return merged_grade({"exposure": exposure * 0.6, "temperature": 5, "contrast": -4, "highlights": -24, "shadows": 14, "saturation": -12, "vibrance": 4, "fade": 12, "grain": 5, "split_tone": {"shadows": "#26434A", "highlights": "#F0D5B5", "strength": 16}})
    return merged_grade({"exposure": exposure, "highlights": highlights, "shadows": shadows, "vibrance": 8, "clarity": 4})


def create_cube(scheme: dict[str, Any], path: str | Path, size: int = 33) -> None:
    """Export only the global base grade. Regional/person masks and per-photo exposure are not LUT-able."""
    clean = {key: value for key, value in scheme.items() if key in DEFAULT_GRADE}
    clean["grain"] = 0
    lines = ["TITLE \"Doubao Photo Grade\"", f"LUT_3D_SIZE {size}", "DOMAIN_MIN 0 0 0", "DOMAIN_MAX 1 1 1"]
    coordinates = np.array([[r / (size - 1), g / (size - 1), b / (size - 1)] for b in range(size) for g in range(size) for r in range(size)], dtype=np.float32)
    graded = apply_grade(coordinates.reshape(-1, 1, 3), clean)[:, 0, :]
    lines.extend(" ".join(f"{float(v):.7f}" for v in pixel) for pixel in graded)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _cjk_font(size: int) -> tuple[Any, bool]:
    for path in (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ):
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size), True
            except OSError:
                pass
    return ImageFont.load_default(), False


def comparison(before: np.ndarray, after: np.ndarray, output: str | Path, title: str = "Before / After", right_label: str = "Retouch + Grade Preview") -> None:
    height = 900
    scale = height / before.shape[0]
    width = max(1, round(before.shape[1] * scale))
    b = np.round(cv2.resize(before, (width, height), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8)
    a = np.round(cv2.resize(after, (width, height), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8)
    canvas = Image.new("RGB", (width * 2 + 16, height + 64), "#17191D")
    canvas.paste(Image.fromarray(b), (0, 64))
    canvas.paste(Image.fromarray(a), (width + 16, 64))
    draw = ImageDraw.Draw(canvas)
    font, cjk = _cjk_font(24)
    if cjk:
        left_text = f"原图  |  {title}"
        right_text = right_label if any(ord(ch) > 127 for ch in right_label) else f"效果  |  {right_label}"
    else:
        clean_title = title.encode("ascii", "ignore").decode("ascii").strip(" |") or "Preview"
        left_text = f"Before | {clean_title}"
        right_text = "Effect (After)"
    def _clamp_text(text: str, max_w: int) -> str:
        if draw.textlength(text, font=font) <= max_w:
            return text
        while len(text) > 2 and draw.textlength(text + "…", font=font) > max_w:
            text = text[:-1]
        return text + "…"
    draw.text((18, 16), _clamp_text(left_text, width - 36), font=font, fill="#E6E9EF")
    draw.text((width + 34, 16), _clamp_text(right_text, width - 52), font=font, fill="#E6E9EF")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    im = canvas
    fd_tmp = output.with_name(f".{output.name}.{id(im)}.tmp{output.suffix}")
    im.save(fd_tmp, quality=92)
    fd_tmp.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("analyze", "reference"):
        p = sub.add_parser(name)
        p.add_argument("inputs", nargs="+")
        p.add_argument("--output", required=True)
    p = sub.add_parser("grade")
    p.add_argument("input")
    p.add_argument("--scheme", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--depth", type=int, choices=[8, 16], default=8)
    p = sub.add_parser("suggest")
    p.add_argument("analysis")
    p.add_argument("--style", choices=["natural", "fresh", "film"], default="natural")
    p.add_argument("--output", required=True)
    args = parser.parse_args()

    if args.command in {"analyze", "reference"}:
        records = []
        for item in args.inputs:
            rgb, _ = read_rgb(item)
            record = {"path": str(Path(item).resolve()), "metrics": analyze_rgb(rgb)}
            if args.command == "reference":
                record["palette"] = palette_rgb(rgb)
            records.append(record)
        output = {"images": records}
        if args.command == "reference" and records:
            output["aggregate"] = {
                "median_luminance": round(float(np.median([r["metrics"]["luminance_mean"] for r in records])), 5),
                "median_saturation": round(float(np.median([r["metrics"]["saturation_mean"] for r in records])), 5),
                "median_gray_cast": np.median([r["metrics"]["gray_cast_rgb"] for r in records], axis=0).round(5).tolist(),
            }
    elif args.command == "grade":
        rgb, metadata = read_rgb(args.input)
        scheme = json.loads(Path(args.scheme).read_text(encoding="utf-8"))
        if "grade" in scheme:
            scheme = scheme["grade"]
        output = {"input": args.input, "output": args.output, "metrics_before": analyze_rgb(rgb)}
        save_rgb(args.output, apply_grade(rgb, scheme), metadata, depth=args.depth)
        output["metrics_after"] = analyze_rgb(read_rgb(args.output)[0])
    else:
        metrics = json.loads(Path(args.analysis).read_text(encoding="utf-8"))
        output = suggest_scheme(metrics, args.style)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "output": str(Path(args.output).resolve())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
