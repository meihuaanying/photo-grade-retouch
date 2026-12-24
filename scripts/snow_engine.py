#!/usr/bin/env python3
"""Deterministic, natural-looking falling-snow overlay.

This is a synthetic effect: it must never be presented as real snowfall recorded in the photo.
Flakes are drawn in three depth layers (far/mid/near), thinned by a low-frequency gust field,
softened per layer, streaked along the fall direction, dimmed over bright areas and over faces,
then screen-blended so highlights never clip harshly.
"""
from __future__ import annotations

import math
import zlib
from typing import Any

import cv2
import numpy as np

REFERENCE_WIDTH = 1600.0
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

DEFAULT_SNOW: dict[str, Any] = {
    "enabled": True,
    "density": 1.0,
    "wind_angle": 14.0,
    "gust": 0.45,
    "face_protect": 0.6,
    "luma_adapt": 0.55,
    "skip_scene": ["indoor"],
    "layers": [
        {"name": "far", "count": 420, "radius": [0.5, 1.1], "opacity": [0.16, 0.42], "softness": 0.55, "streak": 0.0},
        {"name": "mid", "count": 90, "radius": [1.2, 2.6], "opacity": [0.24, 0.58], "softness": 0.9, "streak": 1.6},
        {"name": "near", "count": 12, "radius": [5.0, 12.0], "opacity": [0.09, 0.24], "softness": 3.5, "streak": 5.0},
    ],
}

TOP_KEYS = set(DEFAULT_SNOW) | {"skip_scenes"}
LAYER_KEYS = {"name", "count", "radius", "opacity", "softness", "streak"}


def _num(value: Any, key: str, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"snow.{key} must be a finite number")
    if not lo <= float(value) <= hi:
        raise ValueError(f"snow.{key}={value} outside [{lo}, {hi}]")
    return float(value)


def merged_snow(config: dict[str, Any] | None) -> dict[str, Any]:
    config = config or {}
    if not isinstance(config, dict):
        raise ValueError("snow config must be an object")
    unknown = set(config) - TOP_KEYS
    if unknown:
        raise ValueError(f"Unsupported snow keys: {sorted(unknown)}")
    result = dict(DEFAULT_SNOW)
    result["layers"] = [dict(layer) for layer in DEFAULT_SNOW["layers"]]
    for key, value in config.items():
        if key == "layers":
            if not isinstance(value, list):
                raise ValueError("snow.layers must be a list")
            by_name = {layer["name"]: layer for layer in result["layers"]}
            for layer in value:
                if not isinstance(layer, dict):
                    raise ValueError("snow layer override must be an object")
                unknown_layer = set(layer) - LAYER_KEYS
                if unknown_layer:
                    raise ValueError(f"Unsupported snow layer keys: {sorted(unknown_layer)}")
                name = layer.get("name")
                if not isinstance(name, str) or not name.strip():
                    raise ValueError("Every snow layer needs a non-empty name")
                if name in by_name:
                    by_name[name].update(layer)
                else:
                    base = {"name": name, "count": 50, "radius": [1.0, 2.0], "opacity": [0.1, 0.3], "softness": 0.8, "streak": 0.0}
                    base.update(layer)
                    result["layers"].append(base)
                    by_name[name] = result["layers"][-1]
        elif key == "skip_scenes":
            result["skip_scene"] = value
        else:
            result[key] = value

    if not isinstance(result["enabled"], bool):
        raise ValueError("snow.enabled must be true or false")
    result["density"] = _num(result["density"], "density", 0.0, 10.0)
    result["wind_angle"] = _num(result["wind_angle"], "wind_angle", -90.0, 90.0)
    result["gust"] = _num(result["gust"], "gust", 0.0, 1.0)
    result["face_protect"] = _num(result["face_protect"], "face_protect", 0.0, 1.0)
    result["luma_adapt"] = _num(result["luma_adapt"], "luma_adapt", 0.0, 1.0)
    skip = result.get("skip_scene")
    if skip is None:
        skip_list: list[str] = []
    elif isinstance(skip, str):
        skip_list = [skip]
    elif isinstance(skip, list) and all(isinstance(v, str) for v in skip):
        skip_list = list(skip)
    else:
        raise ValueError("snow.skip_scene must be a string or list of strings (e.g. ['indoor'])")
    result["skip_scene"] = skip_list

    for layer in result["layers"]:
        if isinstance(layer.get("count"), bool) or not isinstance(layer.get("count"), (int, float)) or not math.isfinite(float(layer["count"])) or not 0 <= float(layer["count"]) <= 100000:
            raise ValueError(f"Invalid snow layer count: {layer.get('count')}")
        for field, lo, hi in (("radius", 0.1, 100.0), ("opacity", 0.0, 1.0)):
            pair = layer.get(field)
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError(f"snow layer {field} must be [min, max]")
            lo_v = _num(pair[0], f"{field}[0]", lo, hi)
            hi_v = _num(pair[1], f"{field}[1]", lo, hi)
            if lo_v > hi_v:
                raise ValueError(f"snow layer {field} min must be <= max")
            layer[field] = [lo_v, hi_v]
        layer["softness"] = _num(layer.get("softness", 1.0), "softness", 0.0, 50.0)
        layer["streak"] = _num(layer.get("streak", 0.0), "streak", 0.0, 50.0)
    return result


def snow_skip_reason(snow_config: dict[str, Any] | None, scene: str | None) -> str | None:
    """Shared scene skip rule used identically by previews and batch finalize.

    When 'indoor' is in skip_scene, unclassified ('unknown'/empty) scenes are also skipped
    conservatively so indoor photos never get snow just because a scene label is missing.
    """
    if not snow_config or not snow_config.get("enabled", True):
        return "snow_disabled"
    cfg = merged_snow(snow_config)
    scene_text = str(scene or "").strip().lower()
    skip_set = {s.strip().lower() for s in cfg.get("skip_scene", [])}
    if scene_text and scene_text in skip_set:
        return f"scene_{scene_text}_skipped"
    if "indoor" in skip_set and scene_text in {"", "unknown", "unclassified", "none"}:
        return "scene_unclassified_skipped_indoor_policy"
    return None


def stable_seed(text: str) -> int:
    return zlib.crc32(text.encode("utf-8")) & 0x7FFFFFFF


def _gust_field(rng: np.random.Generator, height: int, width: int, strength: float) -> np.ndarray:
    field = rng.random((7, 5)).astype(np.float32)
    field = cv2.resize(field, (width, height), interpolation=cv2.INTER_CUBIC)
    field = (field - field.min()) / max(float(field.max() - field.min()), 1e-6)
    return np.clip(1.0 - strength + strength * field, 0.12, 1.0)


def _line_kernel(length: float, angle_deg: float) -> np.ndarray:
    size = max(3, int(length) | 1)
    kernel = np.zeros((size, size), np.float32)
    angle = math.radians(angle_deg)
    dx, dy = math.sin(angle), math.cos(angle)
    half = size // 2
    p0 = (int(round(half - dx * half)), int(round(half - dy * half)))
    p1 = (int(round(half + dx * half)), int(round(half + dy * half)))
    cv2.line(kernel, p0, p1, 1.0, 1)
    total = float(kernel.sum())
    return kernel / total if total > 0 else kernel


def _peak_gain(radius: float, sigma: float) -> float:
    size = int(max(9, radius * 6 + sigma * 6)) | 1
    canvas = np.zeros((size, size), np.uint8)
    cv2.circle(canvas, (size // 2, size // 2), max(1, int(round(radius))), 255, -1, lineType=cv2.LINE_AA)
    blurred = cv2.GaussianBlur(canvas.astype(np.float32) / 255.0, (0, 0), sigmaX=sigma)
    return 1.0 / max(float(blurred.max()), 0.25)


def _render_layer(rng: np.random.Generator, height: int, width: int, scale: float, layer: dict[str, Any], keep_prob: np.ndarray, wind_angle: float, density: float) -> tuple[np.ndarray, int]:
    if density <= 0 or float(layer["count"]) <= 0:
        return np.zeros((height, width), np.float32), 0
    base = float(layer["count"]) * scale * scale
    pool = max(64, min(200000, int(math.ceil(base * 12))))
    xs = rng.uniform(0, width, pool)
    ys = rng.uniform(0, height, pool)
    u = rng.random(pool)
    radii_all = rng.uniform(float(layer["radius"][0]), float(layer["radius"][1]), pool) * scale
    opacities_all = float(layer["opacity"][0]) + (float(layer["opacity"][1]) - float(layer["opacity"][0])) * rng.random(pool) ** 2.2
    keep_prob_flat = keep_prob[np.clip(ys.astype(np.int32), 0, height - 1), np.clip(xs.astype(np.int32), 0, width - 1)]
    selected = u < np.clip(density * keep_prob_flat, 0.0, 1.0)
    xs, ys, radii, opacities = xs[selected][:60000], ys[selected][:60000], radii_all[selected][:60000], opacities_all[selected][:60000]
    n = len(xs)
    if n == 0:
        return np.zeros((height, width), np.float32), 0
    canvas = np.zeros((height, width), np.uint8)
    for x, y, radius, opacity in zip(xs, ys, radii, opacities):
        r = max(1, int(round(radius)))
        cx, cy = int(round(x)), int(round(y))
        val = int(round(opacity * 255))
        xa, xb = max(0, cx - r - 1), min(width, cx + r + 2)
        ya, yb = max(0, cy - r - 1), min(height, cy + r + 2)
        if xb > xa and yb > ya:
            patch = np.zeros((yb - ya, xb - xa), np.uint8)
            cv2.circle(patch, (cx - xa, cy - ya), r, val, -1, lineType=cv2.LINE_AA)
            canvas[ya:yb, xa:xb] = np.maximum(canvas[ya:yb, xa:xb], patch)
    snow = canvas.astype(np.float32) / 255.0
    softness = max(0.3, float(layer.get("softness", 1.0)) * scale)
    if softness > 0.3:
        snow = cv2.GaussianBlur(snow, (0, 0), sigmaX=softness)
        ref_radius = 0.5 * (float(layer["radius"][0]) + float(layer["radius"][1])) * scale
        snow = np.clip(snow * _peak_gain(ref_radius, softness), 0, 1)
    streak = float(layer.get("streak", 0.0)) * scale
    if streak >= 1.5:
        snow = cv2.filter2D(snow, -1, _line_kernel(streak, wind_angle))
        snow = np.clip(snow * min(2.2, 1.0 + streak / 9.0), 0, 1)
    return snow, n


def apply_snow(rgb: np.ndarray, config: dict[str, Any] | None = None, seed: int = 0, face_boxes: list[list[float]] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    cfg = merged_snow(config)
    if not cfg.get("enabled", True):
        return rgb, {"enabled": False}
    src = np.clip(np.asarray(rgb, dtype=np.float32), 0, 1)
    height, width = src.shape[:2]
    scale = width / REFERENCE_WIDTH
    density = float(cfg["density"])
    if density <= 0:
        return np.ascontiguousarray(src, dtype=np.float32), {"enabled": False, "density": 0.0, "counts": {}, "reason": "density_zero"}
    rng = np.random.default_rng(int(seed))
    keep_prob = _gust_field(rng, height, width, float(cfg["gust"]))
    snow = np.zeros((height, width), np.float32)
    counts: dict[str, int] = {}
    for layer in cfg["layers"]:
        layer_snow, n = _render_layer(rng, height, width, scale, layer, keep_prob, float(cfg["wind_angle"]), density)
        snow += layer_snow
        counts[str(layer.get("name", "layer"))] = n
    snow = np.clip(snow, 0, 1)
    lum = np.sum(src * LUMA, axis=2)
    snow *= 1.0 - float(cfg["luma_adapt"]) * np.clip((lum - 0.55) / 0.4, 0, 1)
    protect = float(cfg["face_protect"])
    if protect > 0 and face_boxes:
        mask = np.zeros((height, width), np.float32)
        widest = 0.0
        for box in face_boxes:
            x0, y0, x1, y1 = [float(v) for v in box[:4]]
            widest = max(widest, x1 - x0)
            center = (int(round((x0 + x1) / 2)), int(round((y0 + y1) / 2)))
            axes = (max(1, int(round((x1 - x0) * 0.5))), max(1, int(round((y1 - y0) * 0.5))))
            cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(8.0, widest * 0.22))
        snow *= 1.0 - protect * np.clip(mask, 0, 1)
    out = 1.0 - (1.0 - src) * (1.0 - snow[..., None])
    return np.ascontiguousarray(np.clip(out, 0, 1), dtype=np.float32), {"enabled": True, "density": density, "counts": counts, "seed": int(seed), "scale": round(scale, 3), "synthetic": True}
