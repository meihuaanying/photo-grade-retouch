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
    "layers": [
        {"name": "far", "count": 420, "radius": [0.5, 1.1], "opacity": [0.16, 0.42], "softness": 0.55, "streak": 0.0},
        {"name": "mid", "count": 90, "radius": [1.2, 2.6], "opacity": [0.24, 0.58], "softness": 0.9, "streak": 1.6},
        {"name": "near", "count": 12, "radius": [5.0, 12.0], "opacity": [0.09, 0.24], "softness": 3.5, "streak": 5.0},
    ],
}


def merged_snow(config: dict[str, Any] | None) -> dict[str, Any]:
    result = dict(DEFAULT_SNOW)
    result["layers"] = [dict(layer) for layer in DEFAULT_SNOW["layers"]]
    for key, value in (config or {}).items():
        if key == "layers" and isinstance(value, list):
            by_name = {layer["name"]: layer for layer in result["layers"]}
            for layer in value:
                name = layer.get("name")
                if name in by_name:
                    by_name[name].update(layer)
                else:
                    result["layers"].append(dict(layer))
        else:
            result[key] = value
    return result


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
    """Compensate the brightness a soft flake loses when it is blurred."""
    size = int(max(9, radius * 6 + sigma * 6)) | 1
    canvas = np.zeros((size, size), np.uint8)
    cv2.circle(canvas, (size // 2, size // 2), max(1, int(round(radius))), 255, -1, lineType=cv2.LINE_AA)
    blurred = cv2.GaussianBlur(canvas.astype(np.float32) / 255.0, (0, 0), sigmaX=sigma)
    return 1.0 / max(float(blurred.max()), 0.25)


def _render_layer(rng: np.random.Generator, height: int, width: int, scale: float, layer: dict[str, Any], keep_prob: np.ndarray, wind_angle: float) -> tuple[np.ndarray, int]:
    count = int(round(float(layer["count"]) * scale * scale))
    count = max(1, min(count, 60000))
    candidates = count * 2
    xs = rng.uniform(0, width, candidates)
    ys = rng.uniform(0, height, candidates)
    keep = rng.random(candidates) < keep_prob[np.clip(ys.astype(np.int32), 0, height - 1), np.clip(xs.astype(np.int32), 0, width - 1)]
    xs, ys = xs[keep][:count], ys[keep][:count]
    n = len(xs)
    radii = rng.uniform(float(layer["radius"][0]), float(layer["radius"][1]), n) * scale
    # Most flakes are faint; only a few catch the light, which keeps the fall from looking like white noise.
    opacities = float(layer["opacity"][0]) + (float(layer["opacity"][1]) - float(layer["opacity"][0])) * rng.random(n) ** 2.2
    canvas = np.zeros((height, width), np.uint8)
    for x, y, radius, opacity in zip(xs, ys, radii, opacities):
        cv2.circle(canvas, (int(round(x)), int(round(y))), max(1, int(round(radius))), int(round(opacity * 255)), -1, lineType=cv2.LINE_AA)
    snow = canvas.astype(np.float32) / 255.0
    softness = max(0.3, float(layer.get("softness", 1.0)) * scale)
    if softness > 0.3:
        snow = cv2.GaussianBlur(snow, (0, 0), sigmaX=softness)
        snow = np.clip(snow * _peak_gain(float(radii.mean()) if n else 2.0, softness), 0, 1)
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
    rng = np.random.default_rng(int(seed))
    keep_prob = _gust_field(rng, height, width, float(cfg.get("gust", 0.4)))
    snow = np.zeros((height, width), np.float32)
    counts: dict[str, int] = {}
    for layer in cfg["layers"]:
        layer_snow, n = _render_layer(rng, height, width, scale, layer, keep_prob, float(cfg.get("wind_angle", 14.0)))
        snow += layer_snow
        counts[str(layer.get("name", "layer"))] = n
    snow = np.clip(snow, 0, 1)
    lum = np.sum(src * LUMA, axis=2)
    snow *= 1.0 - float(cfg.get("luma_adapt", 0.5)) * np.clip((lum - 0.55) / 0.4, 0, 1)
    protect = float(cfg.get("face_protect", 0.7))
    if protect > 0 and face_boxes:
        mask = np.zeros((height, width), np.float32)
        widest = 0.0
        for box in face_boxes:
            x0, y0, x1, y1 = [float(v) for v in box[:4]]
            widest = max(widest, x1 - x0)
            center = (int(round((x0 + x1) / 2)), int(round((y0 + y1) / 2)))
            axes = (max(1, int(round((x1 - x0) * 0.5))), max(1, int(round((y1 - y0) * 0.5))))
            cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)
        # A wide feather keeps the protected area from reading as a box cut out of the snowfall.
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(8.0, widest * 0.22))
        snow *= 1.0 - protect * np.clip(mask, 0, 1)
    out = 1.0 - (1.0 - src) * (1.0 - snow[..., None])
    return np.ascontiguousarray(np.clip(out, 0, 1), dtype=np.float32), {"enabled": True, "counts": counts, "seed": int(seed), "scale": round(scale, 3), "synthetic": True}
