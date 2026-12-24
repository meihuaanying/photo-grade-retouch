#!/usr/bin/env python3
"""Natural, region-aware portrait finishing.

The engine keeps the original photograph as the source of truth.  Neural models are
used for understanding (body parts and surface normals), not for regenerating a face.
All beauty operations are bounded, masked and reported so an uncertain photograph can
fall back to colour/texture work instead of changing identity.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from color_engine import read_rgb, save_rgb
from retouch_engine import (
    FACE_OVAL,
    LEFT_EYE,
    LIPS,
    RIGHT_EYE,
    _face_box,
    detect_faces,
    detect_landmarks,
    polygon_mask,
    slim_body,
)

from runtime_config import MODEL_HOME as MODEL_ROOT, TOOL_HOME
SAPIENS_SEG = MODEL_ROOT / "sapiens2-seg-0.4b"
SAPIENS_NORMAL = MODEL_ROOT / "sapiens2-normal-0.4b"
MEDIAPIPE_MULTI = MODEL_ROOT / "mediapipe" / "selfie_multiclass_256x256.tflite"
MEDIAPIPE_HAIR = MODEL_ROOT / "mediapipe" / "hair_segmenter.tflite"

LEFT_BROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
RIGHT_BROW = [336, 296, 334, 293, 300, 285, 295, 282, 283, 276]
LEFT_IRIS = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]
NOSE_ALA = [98, 129, 49, 64, 327, 358, 279, 294]
JAW_POINTS = [234, 93, 132, 58, 172, 136, 150, 149, 323, 361, 288, 397, 365, 379]

# Sapiens2 class IDs.  The mapping is from Meta's official SEG.md.
BACKGROUND = 0
APPAREL = 1
EYEGLASS = 2
FACE_NECK = 3
HAIR = 4
BODY_SKIN_IDS = [3, 6, 7, 11, 12, 15, 16, 17, 20, 21, 22]  # includes torso and limbs
CLOTH_IDS = [1, 10, 13, 19, 23]
LIP_IDS = [24, 25]
TEETH_IDS = [26, 27]

PRO_DEFAULTS: dict[str, Any] = {
    "engine": "professional",
    "semantic": "auto",  # production auto -> MediaPipe; Sapiens2 is explicit research-only
    "blemish": 0.50,
    "smoothing": 0.32,
    "even_tone": 0.32,
    "brightness": 0.012,
    "texture": 0.96,
    "dodge_burn": 0.48,
    "under_eye": 0.48,
    "feature_clarity": 0.30,
    "hair_detail": 0.30,
    "hair_finish": 0.18,
    "cloth_finish": 0.18,
    "body_skin_finish": 0.22,
    "background_finish": 0.0,
    "face_slim": 0.0,
    "nose_slim": 0.0,
    "eye_enlarge": 0.0,
    "body_slim": 0.0,
    "normal_relight": 0.0,
    "identity_guard": 1.0,
}


@dataclass
class Understanding:
    labels: np.ndarray
    backend: str
    crop_box: tuple[int, int, int, int]
    normals: np.ndarray | None = None
    warnings: list[str] | None = None
    details: dict[str, Any] | None = None


def _odd(value: float, minimum: int = 3) -> int:
    return max(minimum, int(round(value)) | 1)


def _soft(mask: np.ndarray, sigma: float, erode: float = 0.0) -> np.ndarray:
    data = (mask > 0).astype(np.uint8) * 255
    if erode > 0:
        size = _odd(erode * 2 + 1)
        data = cv2.erode(data, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    return cv2.GaussianBlur(data.astype(np.float32) / 255.0, (0, 0), max(0.6, sigma))


def _connection_mask(shape: tuple[int, int], connections) -> np.ndarray:
    from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarksConnections

    del connections  # kept for call-site readability; polygons are defined below
    return np.zeros(shape, np.uint8)


def _face_feature_masks(shape: tuple[int, int], points: list[tuple[float, float]]) -> dict[str, np.ndarray]:
    h, w = shape
    result = {
        "eyes": polygon_mask(shape, points, LEFT_EYE) | polygon_mask(shape, points, RIGHT_EYE),
        "brows": polygon_mask(shape, points, LEFT_BROW) | polygon_mask(shape, points, RIGHT_BROW),
        "lips": polygon_mask(shape, points, LIPS),
        "oval": polygon_mask(shape, points, FACE_OVAL),
        "nose": polygon_mask(shape, points, NOSE_ALA),
    }
    for key, indices in (("left_iris", LEFT_IRIS), ("right_iris", RIGHT_IRIS)):
        mask = np.zeros(shape, np.uint8)
        valid = [points[i] for i in indices if i < len(points)]
        if valid:
            center = np.mean(valid, axis=0)
            radius = max(1.5, np.mean([np.linalg.norm(np.array(p) - center) for p in valid]))
            cv2.circle(mask, tuple(np.round(center).astype(int)), max(1, round(radius)), 255, -1)
        result[key] = mask
    return result


def _face_quality(rgb: np.ndarray, points: list[tuple[float, float]]) -> dict[str, Any]:
    x0, y0, x1, y1 = _face_box(points)
    fw, fh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    if len(points) < 468:
        return {"geometry_scale": 0.0, "reason": "insufficient_landmarks", "face_width": fw}
    eye_l = np.linalg.norm(np.array(points[33]) - np.array(points[133]))
    eye_r = np.linalg.norm(np.array(points[362]) - np.array(points[263]))
    symmetry = min(eye_l, eye_r) / max(eye_l, eye_r, 1e-6)
    eye_mid = (np.array(points[33]) + np.array(points[263])) * 0.5
    yaw_offset = abs(points[1][0] - eye_mid[0]) / fw
    # A profile or strongly tilted face gets texture/light finishing only.
    frontal = float(np.clip((symmetry - 0.42) / 0.38, 0, 1))
    frontal *= float(np.clip((0.19 - yaw_offset) / 0.11, 0, 1))
    size_factor = float(np.clip((fw - 45.0) / 85.0, 0, 1))
    geometry_scale = frontal * size_factor
    return {
        "geometry_scale": round(geometry_scale, 4),
        "eye_symmetry": round(float(symmetry), 4),
        "yaw_offset": round(float(yaw_offset), 4),
        "face_width": round(fw, 2),
        "face_height": round(fh, 2),
        "reason": "frontal_enough" if geometry_scale > 0.25 else "profile_small_or_occluded",
    }


def _micro_sculpt(rgb: np.ndarray, faces: list[list[tuple[float, float]]], config: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any], list[list[tuple[float, float]]]]:
    """Sub-percent local liquify, disabled automatically on uncertain poses."""
    result = rgb.copy()
    reports = []
    for points in faces:
        quality = _face_quality(rgb, points)
        scale = quality["geometry_scale"]
        x0, y0, x1, y1 = _face_box(points)
        fw, fh = max(1.0, x1 - x0), max(1.0, y1 - y0)
        pad = round(max(fw, fh) * 0.42)
        xa, ya = max(0, int(x0 - pad)), max(0, int(y0 - pad))
        xb, yb = min(rgb.shape[1], int(x1 + pad + 1)), min(rgb.shape[0], int(y1 + pad + 1))
        crop = result[ya:yb, xa:xb].copy()
        local = [(x - xa, y - ya) for x, y in points]
        h, w = crop.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        map_x, map_y = xx.copy(), yy.copy()
        cx = local[1][0]
        max_shift = 0.0
        if scale > 0 and config["face_slim"] > 0:
            shift_max = fw * 0.030 * min(config["face_slim"], 1) * scale
            max_shift = max(max_shift, shift_max)
            for index in JAW_POINTS:
                x, y = local[index]
                direction = 1.0 if x < cx else -1.0
                rx, ry = max(4.0, fw * 0.14), max(5.0, fh * 0.12)
                weight = np.exp(-2.0 * (((xx - x) / rx) ** 2 + ((yy - y) / ry) ** 2))
                map_x -= direction * shift_max * weight
        if scale > 0 and config["nose_slim"] > 0 and len(local) > 358:
            nose_cx = local[1][0]
            nose_w = max(4.0, abs(local[98][0] - local[327][0]))
            shift_max = nose_w * 0.030 * min(config["nose_slim"], 1) * scale
            max_shift = max(max_shift, shift_max)
            for index in (98, 327):
                x, y = local[index]
                direction = 1.0 if x < nose_cx else -1.0
                weight = np.exp(-2.0 * (((xx - x) / (nose_w * 0.72)) ** 2 + ((yy - y) / (fh * 0.075)) ** 2))
                map_x -= direction * shift_max * weight
        if scale > 0 and config["eye_enlarge"] > 0:
            # Deliberately off in the natural profile.  Kept bounded for an explicit user request.
            for eye_indices in (LEFT_EYE, RIGHT_EYE):
                eye = np.array([local[i] for i in eye_indices])
                center = eye.mean(axis=0)
                radius = max(np.ptp(eye[:, 0]), np.ptp(eye[:, 1])) * 1.25
                amount = 0.12 * min(config["eye_enlarge"], 1) * scale
                max_shift = max(max_shift, radius * amount * 0.65)
                dist2 = ((xx - center[0]) ** 2 + (yy - center[1]) ** 2) / max(radius * radius, 1)
                weight = np.exp(-2.5 * dist2)
                map_x -= (xx - center[0]) * amount * weight
                map_y -= (yy - center[1]) * amount * weight
        if max_shift > 0:
            oval = cv2.GaussianBlur((polygon_mask((h, w), local, FACE_OVAL) > 0).astype(np.float32), (0, 0), max(2.0, fw * 0.035))
            allowed = np.clip(oval * 1.35, 0, 1)
            map_x = xx + (map_x - xx) * allowed
            map_y = yy + (map_y - yy) * allowed
            result[ya:yb, xa:xb] = cv2.remap(crop, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        reports.append({**quality, "max_shift_px": round(float(max_shift), 3)})
    if not reports or max((r["max_shift_px"] for r in reports), default=0) <= 0:
        return rgb, {"applied": False, "faces": reports}, faces
    # Fail closed: if the detector loses a formerly visible face, discard geometry entirely.
    after_faces = detect_faces(result)
    matched = 0
    for before in faces:
        b0 = _face_box(before)
        if any(_iou(b0, _face_box(after)) > 0.45 for after in after_faces):
            matched += 1
    if matched < len(faces):
        return rgb, {"applied": False, "rollback": "face_lost_after_geometry", "faces": reports}, faces
    stable_drift = _stable_landmark_drift(faces, after_faces)
    if stable_drift > 0.025 and config.get("identity_guard", 1):
        return rgb, {"applied": False, "rollback": "stable_landmark_drift", "stable_drift": stable_drift, "faces": reports}, faces
    return result, {"applied": True, "faces": reports, "stable_landmark_drift": stable_drift}, after_faces or faces


def _iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + bb - inter, 1e-6)


def _stable_landmark_drift(before_faces, after_faces) -> float:
    stable = [33, 133, 362, 263, 1, 13, 14, 61, 291]
    values = []
    for before in before_faces:
        box = _face_box(before)
        candidates = sorted(after_faces, key=lambda p: _iou(box, _face_box(p)), reverse=True)
        if not candidates:
            continue
        after = candidates[0]
        fw = max(1.0, box[2] - box[0])
        if len(after) <= max(stable):
            continue
        values.append(float(np.mean([np.linalg.norm(np.array(before[i]) - np.array(after[i])) / fw for i in stable])))
    return round(max(values, default=0.0), 5)


def _person_crop(rgb: np.ndarray, faces, poses) -> tuple[int, int, int, int]:
    h, w = rgb.shape[:2]
    boxes = []
    if poses:
        pts = np.array([p for p in poses[0] if 0 <= p[0] < w and 0 <= p[1] < h], np.float32)
        if len(pts) >= 8:
            x0, y0 = pts.min(axis=0)
            x1, y1 = pts.max(axis=0)
            boxes.append((x0, y0, x1, y1))
    boxes.extend(_face_box(face) for face in faces)
    if not boxes:
        return 0, 0, w, h
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes)
    y1 = max(b[3] for b in boxes)
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    pad_x = bw * (0.35 if poses else 1.25)
    pad_y = bh * (0.25 if poses else 0.85)
    return max(0, int(x0 - pad_x)), max(0, int(y0 - pad_y)), min(w, int(x1 + pad_x + 1)), min(h, int(y1 + pad_y + 1))


def _body_finish(rgb: np.ndarray, poses, amount: float) -> tuple[np.ndarray, dict[str, Any]]:
    """Small waist/silhouette correction only for a sufficiently frontal, complete torso."""
    if amount <= 0 or not poses or len(poses[0]) < 25:
        return rgb, {"applied": False, "reason": "pose_unavailable_or_disabled"}
    p = poses[0]
    required = [11, 12, 23, 24]
    if any(not (0 <= p[i][0] < rgb.shape[1] and 0 <= p[i][1] < rgb.shape[0]) for i in required):
        return rgb, {"applied": False, "reason": "torso_out_of_frame"}
    ls, rs, lh, rh = [np.array(p[i], dtype=np.float32) for i in required]
    shoulder_mid, hip_mid = (ls + rs) * 0.5, (lh + rh) * 0.5
    torso_h = float(np.linalg.norm(hip_mid - shoulder_mid))
    shoulder_w, hip_w = float(np.linalg.norm(ls - rs)), float(np.linalg.norm(lh - rh))
    if torso_h < 30 or shoulder_w < 15 or hip_w < 10:
        return rgb, {"applied": False, "reason": "torso_too_small"}
    level = 1.0 - min(1.0, (abs(ls[1] - rs[1]) + abs(lh[1] - rh[1])) / max(torso_h * 0.55, 1))
    frontal = min(1.0, (shoulder_w + hip_w) / max(torso_h * 0.85, 1))
    scale = float(np.clip(level * frontal, 0, 1))
    if scale < 0.38:
        return rgb, {"applied": False, "reason": "side_or_uncertain_pose", "geometry_scale": round(scale, 4)}
    effective = min(amount, 1) * scale
    warped = slim_body(rgb, poses, effective)
    max_shift = hip_w * 0.5 * 0.035 * effective
    return warped, {"applied": True, "geometry_scale": round(scale, 4), "effective_amount": round(effective, 5), "estimated_max_shift_px": round(max_shift, 3)}


@lru_cache(maxsize=1)
def _load_sapiens(kind: str):
    import torch
    from transformers import AutoImageProcessor, Sapiens2ForNormalEstimation, Sapiens2ForSemanticSegmentation

    root = SAPIENS_SEG if kind == "seg" else SAPIENS_NORMAL
    weight = root / "model.safetensors"
    if not weight.is_file() or (root / "config.json").stat().st_size == 0:
        raise FileNotFoundError(f"Sapiens2 weights not ready: {weight}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    processor = AutoImageProcessor.from_pretrained(root, local_files_only=True)
    cls = Sapiens2ForSemanticSegmentation if kind == "seg" else Sapiens2ForNormalEstimation
    model = cls.from_pretrained(root, local_files_only=True, dtype=dtype).to(device).eval()
    return processor, model, device, dtype


def _sapiens_labels(rgb: np.ndarray, crop_box: tuple[int, int, int, int]) -> np.ndarray:
    import torch
    from PIL import Image

    x0, y0, x1, y1 = crop_box
    crop = np.round(np.clip(rgb[y0:y1, x0:x1], 0, 1) * 255).astype(np.uint8)
    processor, model, device, dtype = _load_sapiens("seg")
    inputs = processor(images=Image.fromarray(crop), return_tensors="pt")
    inputs = {k: v.to(device=device, dtype=dtype if k == "pixel_values" else v.dtype) for k, v in inputs.items()}
    with torch.inference_mode():
        logits = model(**inputs).logits
        labels = logits.argmax(dim=1)[0].to(torch.uint8).cpu().numpy()
    labels = cv2.resize(labels, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
    full = np.zeros(rgb.shape[:2], np.uint8)
    full[y0:y1, x0:x1] = labels
    return full


def _sapiens_normals(rgb: np.ndarray, crop_box: tuple[int, int, int, int]) -> np.ndarray:
    import torch
    from PIL import Image

    x0, y0, x1, y1 = crop_box
    crop = np.round(np.clip(rgb[y0:y1, x0:x1], 0, 1) * 255).astype(np.uint8)
    processor, model, device, dtype = _load_sapiens("normal")
    inputs = processor(images=Image.fromarray(crop), return_tensors="pt")
    inputs = {k: v.to(device=device, dtype=dtype if k == "pixel_values" else v.dtype) for k, v in inputs.items()}
    with torch.inference_mode():
        outputs = model(**inputs)
        ah = min(1024, crop.shape[0])
        aw = max(1, round(ah * crop.shape[1] / crop.shape[0]))
        result = processor.post_process_normal_estimation(outputs, source_sizes=[crop.shape[:2]], target_sizes=[(ah, aw)])[0]["normals"]
        normal = result.permute(1, 2, 0).float().cpu().numpy()
    normal = cv2.resize(normal, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    full = np.zeros((*rgb.shape[:2], 3), np.float16)
    full[y0:y1, x0:x1] = normal.astype(np.float16)
    return full


@lru_cache(maxsize=2)
def _mp_segmenter(kind: str):
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    model = MEDIAPIPE_MULTI if kind == "multi" else MEDIAPIPE_HAIR
    from download_utils import verify_file
    from model_manifest import MEDIAPIPE_MODELS
    spec = MEDIAPIPE_MODELS[model.name]
    if not verify_file(model, size=spec["size"], sha256=spec["sha256"]):
        raise FileNotFoundError(f"MediaPipe model missing or hash mismatch: {model}; run prepare_models.py --target mediapipe")
    options = vision.ImageSegmenterOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.IMAGE,
        output_category_mask=True,
        output_confidence_masks=False,
    )
    return vision.ImageSegmenter.create_from_options(options)


def _mp_crop_box(shape: tuple[int, int], box, scale: float = 3.8) -> tuple[int, int, int, int] | None:
    h, w = shape
    x0, y0, x1, y1 = [float(v) for v in box]
    fw, fh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    side = max(fw * scale, fh * (scale - 0.4), 48.0)
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    xa, ya = max(0, int(cx - side * 0.5)), max(0, int(cy - side * 0.5))
    xb, yb = min(w, int(cx + side * 0.5 + 1)), min(h, int(cy + side * 0.5 + 1))
    if xb - xa < 32 or yb - ya < 32:
        return None
    return xa, ya, xb, yb


def _mp_source_labels(source: np.ndarray) -> np.ndarray:
    labels = np.zeros(source.shape, np.uint8)
    labels[source == 1] = HAIR
    labels[source == 2] = 22
    labels[source == 3] = FACE_NECK
    labels[source == 4] = APPAREL
    labels[source == 5] = EYEGLASS
    return labels


def _mp_labels(rgb: np.ndarray, face_boxes=None) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    import mediapipe as mp

    h, w = rgb.shape[:2]
    scale = min(1.0, 1600 / max(h, w))
    small = cv2.resize(np.round(rgb * 255).astype(np.uint8), (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small))
    result = _mp_segmenter("multi").segment(image)
    labels = _mp_source_labels(result.category_mask.numpy_view().copy())
    labels = cv2.resize(labels, (w, h), interpolation=cv2.INTER_NEAREST)
    warnings = []
    try:
        hair_result = _mp_segmenter("hair").segment(image)
        hair = cv2.resize(hair_result.category_mask.numpy_view(), (w, h), interpolation=cv2.INTER_NEAREST)
        labels[hair > 0] = HAIR
    except Exception as exc:
        warnings.append(f"hair_segmenter: {exc}")

    # A 256px whole-frame mask is too coarse for a high-resolution portrait.
    # Re-run around each face and let the central crop result dominate; the whole
    # frame still supplies body clothing and context outside the crop.
    refined = 0
    for box in face_boxes or []:
        crop_box = _mp_crop_box((h, w), box)
        if crop_box is None:
            continue
        x0, y0, x1, y1 = crop_box
        crop8 = np.round(np.clip(rgb[y0:y1, x0:x1], 0, 1) * 255).astype(np.uint8)
        crop_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop8))
        try:
            local_result = _mp_segmenter("multi").segment(crop_image)
            local = _mp_source_labels(local_result.category_mask.numpy_view().copy())
            local = cv2.resize(local, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
            ch, cw = local.shape
            yy, xx = np.mgrid[0:ch, 0:cw]
            feather = max(2.0, min(ch, cw) * 0.09)
            distance = np.minimum(np.minimum(xx, cw - 1 - xx), np.minimum(yy, ch - 1 - yy)).astype(np.float32)
            weight = np.clip(distance / feather, 0, 1)
            weight = weight * weight * (3 - 2 * weight)
            target = labels[y0:y1, x0:x1]
            take = (local != BACKGROUND) & (weight >= 0.42)
            target[take] = local[take]
            try:
                local_hair_result = _mp_segmenter("hair").segment(crop_image)
                local_hair = cv2.resize(local_hair_result.category_mask.numpy_view(), (cw, ch), interpolation=cv2.INTER_NEAREST)
                target[(local_hair > 0) & (weight >= 0.35)] = HAIR
            except Exception as exc:
                warnings.append(f"hair_crop: {exc}")
            refined += 1
        except Exception as exc:
            warnings.append(f"face_crop: {exc}")
    return labels, warnings, {"whole_frame_max_side": 1600, "refined_face_crops": refined, "crop_scale": 3.8, "whole_frame_weight_at_crop_center": 0.15}


def understand(rgb: np.ndarray, faces, poses, requested: str = "auto", use_normals: bool = False) -> Understanding:
    crop_box = _person_crop(rgb, faces, poses)
    warnings: list[str] = []
    if requested == "sapiens2":
        # Research-only explicit path.  Do not select this for real-person production:
        # the Sapiens2 license contains additional biometric-processing restrictions.
        labels = _sapiens_labels(rgb, crop_box)
        normals = None
        if use_normals:
            try:
                normals = _sapiens_normals(rgb, crop_box)
            except Exception as exc:
                warnings.append(f"normal_fallback: {exc}")
        return Understanding(labels, "sapiens2-0.4b-research-only", crop_box, normals, warnings)
    if requested not in {"auto", "mediapipe", "sapiens2"}:
        raise ValueError(f"Unsupported semantic backend: {requested!r}")
    if requested in {"auto", "mediapipe"}:
        try:
            labels, extra, details = _mp_labels(rgb, [_face_box(face) for face in faces])
            warnings.extend(extra)
            return Understanding(labels, "mediapipe-selfie-multiclass+hair+face-crops", crop_box, None, warnings, details)
        except Exception as exc:
            warnings.append(f"mediapipe_fallback: {exc}")
    labels = np.zeros(rgb.shape[:2], np.uint8)
    for face in faces:
        labels[polygon_mask(labels.shape, face, FACE_OVAL) > 0] = FACE_NECK
    return Understanding(labels, "landmarks-only", crop_box, None, warnings, {})


def _ellipse_mask(shape, center, radii, angle=0) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    cv2.ellipse(mask, tuple(np.round(center).astype(int)), tuple(np.round(np.maximum(radii, 1)).astype(int)), float(angle), 0, 360, 255, -1)
    return mask


def _blemish_repair(crop: np.ndarray, skin: np.ndarray, amount: float, scale: float) -> tuple[np.ndarray, int, float]:
    if amount <= 0 or skin.max() <= 0:
        return crop, 0, 0.0
    lab = cv2.cvtColor(np.clip(crop, 0, 1), cv2.COLOR_RGB2LAB)
    L = lab[..., 0]
    blur = cv2.GaussianBlur(L, (0, 0), max(1.0, 1.6 * scale))
    dark = np.clip(blur - L, 0, None)
    red = np.clip(lab[..., 1] - cv2.GaussianBlur(lab[..., 1], (0, 0), max(1.2, 2.0 * scale)), 0, None)
    candidates = (((dark > max(2.6, 6.8 - amount * 5)) | (red > max(1.8, 4.8 - amount * 3))) & (skin > 0.68)).astype(np.uint8)
    size = _odd(2.2 * scale)
    candidates = cv2.morphologyEx(candidates, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    count, cc, stats, _ = cv2.connectedComponentsWithStats(candidates, 8)
    selected = np.zeros_like(candidates)
    kept = 0
    max_area = max(24, round(95 * scale * scale))
    min_area = max(2, round(1.6 * scale * scale))
    for idx in range(1, count):
        area = stats[idx, cv2.CC_STAT_AREA]
        if min_area <= area <= max_area:
            selected[cc == idx] = 255
            kept += 1
            if kept >= 120:
                break
    if not kept:
        return crop, 0, 0.0
    source8 = np.round(np.clip(crop, 0, 1) * 255).astype(np.uint8)
    repaired = cv2.inpaint(source8, selected, max(1.5, 2.0 * scale), cv2.INPAINT_TELEA).astype(np.float32) / 255.0
    # Reduce rather than erase: freckles/moles and real texture must not disappear wholesale.
    alpha = _soft(selected, 0.65 * scale)[..., None] * min(0.72, amount * 1.25)
    return crop * (1 - alpha) + repaired * alpha, kept, float(alpha.max())


def _skin_finish(crop: np.ndarray, skin: np.ndarray, features: dict[str, np.ndarray], points: list[tuple[float, float]], offset: tuple[int, int], config: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    original = crop.copy()
    h, w = crop.shape[:2]
    scale = max(h, w) / 720.0
    protect = features["eyes"] | features["brows"] | features["lips"] | features["nose"]
    protect = cv2.dilate(protect, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(3 * scale), _odd(3 * scale))))
    skin = skin * (1 - _soft(protect, 0.7 * scale))
    skin = np.clip(skin, 0, 1).astype(np.float32)
    crop, blemishes, repair_alpha = _blemish_repair(crop, skin, config["blemish"], scale)

    # Frequency-aware base polish.  Fine detail is explicitly re-injected, not blurred away.
    before_detail = original - cv2.GaussianBlur(original, (0, 0), max(0.65, 0.85 * scale))
    smoothing = min(config["smoothing"], 0.7)
    if smoothing > 0:
        base = cv2.bilateralFilter(crop, 0, 0.035 + smoothing * 0.035, max(1.5, 3.0 * scale))
        fine = crop - cv2.GaussianBlur(crop, (0, 0), max(0.65, 0.85 * scale))
        target = np.clip(base + fine * float(np.clip(config["texture"], 0.65, 1.08)), 0, 1)
        alpha = (skin * smoothing)[..., None]
        crop = crop * (1 - alpha) + target * alpha

    lab = cv2.cvtColor(np.clip(crop, 0, 1), cv2.COLOR_RGB2LAB)
    original_lab = cv2.cvtColor(np.clip(original, 0, 1), cv2.COLOR_RGB2LAB)
    L = lab[..., 0]
    even = min(config["even_tone"], 0.65)
    for channel in (1, 2):
        averaged = cv2.GaussianBlur(lab[..., channel], (0, 0), max(3.0, 8.0 * scale))
        lab[..., channel] += (averaged - lab[..., channel]) * even * skin
    lab[..., 0] += float(np.clip(config["brightness"], -0.1, 0.1)) * 65.0 * skin

    # Multi-scale dodge & burn: reduce broad blotches and oily hotspots without flattening anatomy.
    L = lab[..., 0]
    medium = cv2.GaussianBlur(L, (0, 0), max(2.0, 5.0 * scale))
    broad = cv2.GaussianBlur(L, (0, 0), max(5.0, 14.0 * scale))
    shadow = np.clip(broad - medium - 0.8, 0, 8)
    hotspot = np.clip(medium - broad - 3.0, 0, 10)
    db = min(config["dodge_burn"], 0.75)
    lab[..., 0] += skin * db * (shadow * 0.72 - hotspot * 0.28 + (medium - broad) * 0.055)

    # Local under-eye correction is driven by the difference from the surrounding cheek.
    ue = min(config["under_eye"], 0.7)
    under_mask = np.zeros((h, w), np.float32)
    ox, oy = offset
    local_points = [(x - ox, y - oy) for x, y in points]
    local_features = _face_feature_masks((h, w), local_points)
    x0, y0, x1, y1 = _face_box(local_points)
    fw, fh = max(1, x1 - x0), max(1, y1 - y0)
    for eye_indices in (LEFT_EYE, RIGHT_EYE):
        eye = np.array([local_points[i] for i in eye_indices])
        center = eye.mean(axis=0)
        eye_w = max(5.0, np.ptp(eye[:, 0]))
        lower = center + np.array([0, fh * 0.045])
        mask = _ellipse_mask((h, w), lower, (eye_w * 0.62, fh * 0.037))
        under_mask = np.maximum(under_mask, _soft(mask, max(1.0, fh * 0.012)))
    under_mask *= skin * (1 - _soft(local_features["eyes"], 1.0))
    if under_mask.max() > 0:
        L = lab[..., 0]
        local_base = cv2.GaussianBlur(L, (0, 0), max(4, 10 * scale))
        deficit = np.clip(local_base - cv2.GaussianBlur(L, (0, 0), max(1.5, 3.0 * scale)) - 0.3, 0, 5)
        need = np.clip(deficit / 1.8, 0, 1)
        lab[..., 0] += under_mask * ue * (deficit * 0.95 + need * 1.6)
        blue_deficit = cv2.GaussianBlur(lab[..., 2], (0, 0), max(4, 10 * scale)) - cv2.GaussianBlur(lab[..., 2], (0, 0), max(1.5, 3 * scale))
        lab[..., 2] += under_mask * ue * blue_deficit * 0.22
        red_deficit = cv2.GaussianBlur(lab[..., 1], (0, 0), max(4, 10 * scale)) - cv2.GaussianBlur(lab[..., 1], (0, 0), max(1.5, 3 * scale))
        lab[..., 1] += under_mask * ue * red_deficit * 0.22

    toned = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    # Lab edits (chroma evening, brightness, dodge/burn, under-eye) already include skin/under-eye masks.
    crop = np.clip(toned, 0, 1)

    # Restore fine texture if the processing chain removed too much.  Never add synthetic pores.
    after_detail = crop - cv2.GaussianBlur(crop, (0, 0), max(0.65, 0.85 * scale))
    crop = np.clip(crop + before_detail * (skin * 0.12)[..., None] - after_detail * (skin * 0.04)[..., None], 0, 1)
    skin_hard = skin > 0.45
    if skin_hard.sum() > 100:
        bstd = float(np.std(before_detail[skin_hard]))
        astd = float(np.std((crop - cv2.GaussianBlur(crop, (0, 0), max(0.65, 0.85 * scale)))[skin_hard]))
        texture_ratio = astd / max(bstd, 1e-6)
    else:
        texture_ratio = 1.0
    return crop, {
        "blemishes_reduced": blemishes,
        "repair_alpha_max": round(repair_alpha, 4),
        "texture_ratio": round(texture_ratio, 4),
        "skin_pixels": int(skin_hard.sum()),
        "dodge_burn": db,
        "under_eye": ue,
    }


def _feature_finish(crop: np.ndarray, points, offset, config) -> tuple[np.ndarray, dict[str, Any]]:
    ox, oy = offset
    local = [(x - ox, y - oy) for x, y in points]
    masks = _face_feature_masks(crop.shape[:2], local)
    scale = max(crop.shape[:2]) / 720.0
    amount = min(config["feature_clarity"], 0.7)
    # 1) Clarity sharpening with a single mask application.
    detail = crop - cv2.GaussianBlur(crop, (0, 0), max(0.45, 0.65 * scale))
    clarity_mask = np.maximum.reduce([_soft(masks[k], 0.6 * scale) for k in ("eyes", "brows", "lips")])
    target = np.clip(crop + detail * (amount * 0.38), 0, 1)
    crop = crop * (1 - clarity_mask[..., None]) + target * clarity_mask[..., None]

    # 2) Eye-white de-yellowing in OpenCV float32 Lab (L in 0..100, neutral a/b == 0, NOT uint8's 128).
    #    Subtract only positive yellow excess (b* > 0) inside the sclera: neutral eye whites have
    #    yellow_excess == 0, so they can never be pushed blue.
    lab = cv2.cvtColor(np.clip(crop, 0, 1), cv2.COLOR_RGB2LAB)
    iris = masks["left_iris"] | masks["right_iris"]
    whites = ((masks["eyes"] > 0) & (iris == 0) & (lab[..., 0] > 35)).astype(np.float32)
    whites = _soft(whites, max(0.35, 0.45 * scale))
    yellow_before = np.maximum(lab[..., 2], 0.0)
    reduce_factor = min(1.0, amount * 0.55)
    lab[..., 2] -= yellow_before * whites * reduce_factor
    lab[..., 0] += whites * amount * 3.0
    enhanced = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    # All Lab deltas are already masked by whites; do not multiply by whites a second time.
    crop = enhanced
    yellow_after = np.maximum(cv2.cvtColor(crop, cv2.COLOR_RGB2LAB)[..., 2], 0.0)
    sclera_core = whites > 0.6
    mean_yellow_reduction = float(np.mean((yellow_before - yellow_after)[sclera_core])) if sclera_core.any() else 0.0
    return crop, {
        "feature_clarity": amount,
        "eye_white_pixels": int((whites > 0.4).sum()),
        "sclera_mean_yellow_reduction": round(mean_yellow_reduction, 4),
    }


def _masked_region_finish(rgb: np.ndarray, mask: np.ndarray, kind: str, amount: float) -> tuple[np.ndarray, dict[str, Any]]:
    if amount <= 0 or cv2.countNonZero((mask > 0.2).astype(np.uint8)) < 150:
        return rgb, {"applied": False, "pixels": 0}
    x, y, w, h = cv2.boundingRect((mask > 0.2).astype(np.uint8))
    pad = round(max(w, h) * 0.06) + 4
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(rgb.shape[1], x + w + pad), min(rgb.shape[0], y + h + pad)
    crop = rgb[y0:y1, x0:x1].copy()
    alpha = mask[y0:y1, x0:x1].astype(np.float32)
    scale = max(crop.shape[:2]) / 1100.0
    lab = cv2.cvtColor(np.clip(crop, 0, 1), cv2.COLOR_RGB2LAB)
    if kind == "hair":
        detail = crop - cv2.GaussianBlur(crop, (0, 0), max(0.55, 0.85 * scale))
        noise_gate = np.clip((lab[..., 0] - 5) / 30, 0, 1)
        result = np.clip(crop + detail * (alpha * amount * noise_gate * 0.48)[..., None], 0, 1)
        L = lab[..., 0]
        low = cv2.GaussianBlur(L, (0, 0), max(2, 4 * scale))
        broad = cv2.GaussianBlur(L, (0, 0), max(5, 12 * scale))
        shine = np.clip(low - broad, -8, 8)
        lab2 = cv2.cvtColor(result, cv2.COLOR_RGB2LAB)
        lab2[..., 0] += shine * alpha * config_safe(amount) * 0.05
        polished = cv2.cvtColor(lab2, cv2.COLOR_LAB2RGB)
        result = result * (1 - (alpha * 0.25)[..., None]) + polished * (alpha * 0.25)[..., None]
    elif kind == "cloth":
        # Reduce small colour noise in flat fabric while preserving weave, seams and printed graphics.
        chroma = lab[..., 1:3]
        # Chroma cleanup is low-frequency.  Filtering it at a capped resolution
        # avoids a huge bilateral kernel on 20MP photographs; full-res weave and
        # seams are restored from the original detail below.
        filter_ratio = min(1.0, 1400.0 / max(crop.shape[:2]))
        filter_size = (max(1, round(crop.shape[1] * filter_ratio)), max(1, round(crop.shape[0] * filter_ratio)))
        small_chroma = cv2.resize(chroma, filter_size, interpolation=cv2.INTER_AREA) if filter_ratio < 1 else chroma
        small_sigma = max(2.0, 3.5 * scale * filter_ratio)
        smooth_small = np.stack([
            cv2.bilateralFilter(small_chroma[..., channel], 0, 5.0, small_sigma)
            for channel in range(2)
        ], axis=-1)
        smooth_chroma = cv2.resize(smooth_small, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_LINEAR) if filter_ratio < 1 else smooth_small
        local_std = cv2.GaussianBlur((lab[..., 0] - cv2.GaussianBlur(lab[..., 0], (0, 0), 2.0)) ** 2, (0, 0), 2.0)
        flat = np.exp(-local_std * 0.8)
        lab[..., 1:3] = chroma * (1 - (alpha * flat * amount * 0.35)[..., None]) + smooth_chroma * (alpha * flat * amount * 0.35)[..., None]
        result = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        detail = crop - cv2.GaussianBlur(crop, (0, 0), max(0.7, 1.1 * scale))
        result = np.clip(result + detail * (alpha * amount * 0.16)[..., None], 0, 1)
    else:  # body skin
        smooth = cv2.bilateralFilter(crop, 0, 0.045, max(2, 3.0 * scale))
        detail = crop - cv2.GaussianBlur(crop, (0, 0), max(0.6, 0.9 * scale))
        result = np.clip(smooth + detail * 0.92, 0, 1)
    out = crop * (1 - (alpha * (amount if kind == "body" else 1.0))[..., None]) + result * (alpha * (amount if kind == "body" else 1.0))[..., None]
    rgb = rgb.copy()
    rgb[y0:y1, x0:x1] = out
    return rgb, {"applied": True, "pixels": int((alpha > 0.2).sum()), "box": [x0, y0, x1, y1]}


def config_safe(value: float) -> float:
    return float(np.clip(value, 0, 1))


def _normal_relight(rgb: np.ndarray, labels: np.ndarray, normals: np.ndarray | None, amount: float) -> tuple[np.ndarray, dict[str, Any]]:
    if normals is None or amount <= 0:
        return rgb, {"applied": False}
    mask = np.isin(labels, BODY_SKIN_IDS) | (labels == FACE_NECK)
    if mask.sum() < 300:
        return rgb, {"applied": False}
    n = normals.astype(np.float32)
    valid = mask & (np.linalg.norm(n, axis=2) > 0.5)
    if valid.sum() < 300:
        return rgb, {"applied": False}
    lab = cv2.cvtColor(np.clip(rgb, 0, 1), cv2.COLOR_RGB2LAB)
    L = lab[..., 0]
    ys, xs = np.where(valid)
    step = max(1, len(xs) // 12000)
    xs, ys = xs[::step], ys[::step]
    nn = n[ys, xs]
    target = np.log(np.clip(L[ys, xs], 2, 100) / 100.0)
    design = np.concatenate([nn, np.ones((len(nn), 1), np.float32)], axis=1)
    try:
        coeff, *_ = np.linalg.lstsq(design, target, rcond=None)
        light = coeff[:3]
        norm = np.linalg.norm(light)
        if norm < 1e-5:
            return rgb, {"applied": False}
        light /= norm
        shading = np.clip(np.sum(n * light.reshape(1, 1, 3), axis=2), -1, 1)
        # A small frontal fill reduces harsh side shadow; original directional light remains dominant.
        fill = np.clip(n[..., 2], 0, 1)
        current = np.clip(shading, 0, 1)
        desired = 0.88 * current + 0.12 * fill
        delta = np.clip((desired - current) * 22.0 * amount, -1.4, 1.8)
        soft = _soft(valid.astype(np.uint8), 2.0)
        lab[..., 0] += delta * soft
        result = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        alpha = soft[..., None]
        result = rgb * (1 - alpha) + result * alpha
        return np.clip(result, 0, 1), {"applied": True, "light_vector": [round(float(v), 4) for v in light], "max_L_delta": round(float(np.max(np.abs(delta * soft))), 4)}
    except Exception as exc:
        return rgb, {"applied": False, "error": str(exc)}


def _debug_understanding(rgb: np.ndarray, understanding: Understanding, directory: str) -> None:
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    labels = understanding.labels
    rng = np.random.default_rng(2904)
    palette = np.vstack([[[0, 0, 0]], rng.integers(45, 245, size=(28, 3), dtype=np.uint8)]).astype(np.uint8)
    color = palette[np.clip(labels, 0, 28)]
    base = np.round(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    overlay = np.round(base * 0.48 + color * 0.52).astype(np.uint8)
    for name, data in (("01-分区标签.png", labels), ("02-分区叠加.jpg", overlay)):
        ext = ".png" if name.endswith(".png") else ".jpg"
        cv2.imencode(ext, data)[1].tofile(root / name)
    for name, ids in (("03-皮肤.png", BODY_SKIN_IDS), ("04-头发.png", [HAIR]), ("05-衣物.png", CLOTH_IDS)):
        mask = (np.isin(labels, ids).astype(np.uint8) * 255)
        cv2.imencode(".png", mask)[1].tofile(root / name)
    if understanding.normals is not None:
        normal = np.round(np.clip(understanding.normals.astype(np.float32) * 0.5 + 0.5, 0, 1) * 255).astype(np.uint8)
        cv2.imencode(".jpg", normal)[1].tofile(root / "06-表面法线.jpg")


def retouch_professional(
    rgb: np.ndarray,
    overrides: dict[str, Any] | None = None,
    *,
    allow_restricted_research: bool = False,
    debug_dir: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    from retouch_engine import validate_retouch_overrides

    clean = validate_retouch_overrides(
        overrides or {},
        strict_v2=True,
        allow_restricted_research=allow_restricted_research,
    )
    config = dict(PRO_DEFAULTS)
    config.update(clean)
    config["engine"] = "professional"
    if not allow_restricted_research:
        config["semantic"] = str(config.get("semantic", "auto")) if config.get("semantic", "auto") in {"auto", "mediapipe"} else "auto"
        config["normal_relight"] = 0.0
        config["identity_guard"] = 1.0
    if debug_dir:
        config["_debug_dir"] = str(debug_dir)
    rgb = np.ascontiguousarray(rgb, dtype=np.float32)
    original = rgb.copy()
    started = time.perf_counter()
    _zero_keys = (
        "blemish", "smoothing", "even_tone", "dodge_burn", "under_eye", "feature_clarity",
        "hair_detail", "hair_finish", "cloth_finish", "body_skin_finish", "background_finish",
        "face_slim", "nose_slim", "eye_enlarge", "body_slim",
    )
    if (
        float(config.get("brightness", 0.0)) == 0.0
        and float(config.get("normal_relight", 0.0)) == 0.0
        and all(float(config.get(k, 0.0)) == 0.0 for k in _zero_keys)
    ):
        # All strength/geometry sliders are 0: no model inference needed, pixels are an exact no-op.
        return original.copy(), {
            "engine": "professional-region-aware-v1",
            "elapsed_seconds": round(time.perf_counter() - started, 6),
            "skipped_zero_intensity": True,
            "faces_detected": 0,
            "faces": [],
            "face_boxes": [],
            "detect_mode": "skipped",
            "geometry": {"applied": False},
            "semantic_backend": "skipped_zero_intensity",
            "semantic_crop": [0, 0, int(rgb.shape[1]), int(rgb.shape[0])],
            "semantic_details": {},
            "semantic_warnings": [],
            "normal_available": False,
            "normal_relight": {"applied": False},
            "hair": {"applied": False},
            "clothing": {"applied": False},
            "body_skin": {"applied": False},
            "identity_check": {
                "final_faces": 0, "stable_landmark_drift": 0.0, "geometry_landmark_drift": 0.0,
                "drift_check": "skipped_no_change", "structural_face_change": False, "pass": True,
            },
            "quality_gate": {
                "identity": True, "texture": True, "semantic": True, "normal": True,
                "change_budget": True, "pass": True,
            },
            "mean_absolute_rgb_change": 0.0,
            "body_geometry_applied": False,
            "body_geometry": {"applied": False},
            "config": config,
        }
    faces, mode = detect_faces(rgb, return_mode=True)
    poses = detect_landmarks(rgb, pose=True)
    geometry, geometry_report, geo_faces = _micro_sculpt(rgb, faces, config)
    if geometry_report.get("applied"):
        rgb = geometry
        faces = geo_faces
    rgb, body_geometry_report = _body_finish(rgb, poses, config["body_slim"])
    understanding = understand(rgb, faces, poses, str(config.get("semantic", "auto")), use_normals=config["normal_relight"] > 0)
    if config.get("_debug_dir"):
        _debug_understanding(rgb, understanding, str(config["_debug_dir"]))
    labels = understanding.labels
    reports = []
    for points in faces:
        x0, y0, x1, y1 = _face_box(points)
        fw, fh = x1 - x0, y1 - y0
        pad = round(max(fw, fh) * 0.14)
        xa, ya, xb, yb = max(0, int(x0 - pad)), max(0, int(y0 - pad)), min(rgb.shape[1], int(x1 + pad + 1)), min(rgb.shape[0], int(y1 + pad + 1))
        if xb - xa < 28 or yb - ya < 28:
            continue
        crop = rgb[ya:yb, xa:xb].copy()
        local = [(x - xa, y - ya) for x, y in points]
        masks = _face_feature_masks(crop.shape[:2], local)
        semantic_skin = (labels[ya:yb, xa:xb] == FACE_NECK).astype(np.uint8)
        if semantic_skin.sum() < 100:
            semantic_skin = masks["oval"]
        skin = _soft(semantic_skin & (masks["oval"] > 0), max(0.8, fw * 0.006), erode=max(0.5, fw * 0.003))
        crop, report = _skin_finish(crop, skin, masks, points, (xa, ya), config)
        crop, feature_report = _feature_finish(crop, points, (xa, ya), config)
        rgb[ya:yb, xa:xb] = crop
        reports.append({**_face_quality(rgb, points), **report, **feature_report, "box": [xa, ya, xb, yb]})

    hair_mask = _soft(labels == HAIR, 1.4)
    rgb, hair_report = _masked_region_finish(rgb, hair_mask, "hair", config["hair_detail"] + config["hair_finish"])
    cloth_mask = _soft(np.isin(labels, CLOTH_IDS), 1.2)
    rgb, cloth_report = _masked_region_finish(rgb, cloth_mask, "cloth", config["cloth_finish"])
    body_mask = _soft(np.isin(labels, BODY_SKIN_IDS) & (labels != FACE_NECK), 1.3)
    rgb, body_report = _masked_region_finish(rgb, body_mask, "body", config["body_skin_finish"])
    rgb, relight_report = _normal_relight(rgb, labels, understanding.normals, config["normal_relight"])

    final_faces = detect_faces(rgb)
    stable_drift = _stable_landmark_drift(faces, final_faces) if faces else 0.0
    mean_delta = float(np.mean(np.abs(rgb - original)))
    face_geometry_applied = bool(geometry_report.get("applied"))
    geometry_drift = float(geometry_report.get("stable_landmark_drift", 0) or 0) if face_geometry_applied else 0.0
    enforced_drift = max(stable_drift, geometry_drift) if face_geometry_applied else stable_drift
    # A side-profile detector can change landmark indexing after even a tiny
    # color edit.  With no face warp there is no structural identity change to
    # measure, so retain the observed drift as diagnostics instead of treating
    # it as proof of deformation.  Any real face warp keeps the hard drift gate.
    identity_pass = len(final_faces) >= len(faces)
    if face_geometry_applied:
        identity_pass = identity_pass and enforced_drift <= 0.03
    texture_ratios = [float(item["texture_ratio"]) for item in reports if "texture_ratio" in item]
    texture_pass = all(0.68 <= value <= 1.45 for value in texture_ratios)
    semantic_pass = understanding.backend != "landmarks-only" or not faces
    normal_pass = config["normal_relight"] <= 0 or bool(relight_report.get("applied"))
    report = {
        "engine": "professional-region-aware-v1",
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "faces_detected": len(faces),
        "faces": reports,
        "face_boxes": [[round(v, 1) for v in _face_box(p)] for p in faces],
        "detect_mode": mode,
        "geometry": geometry_report,
        "semantic_backend": understanding.backend,
        "semantic_crop": list(understanding.crop_box),
        "semantic_details": understanding.details or {},
        "semantic_warnings": understanding.warnings or [],
        "normal_available": understanding.normals is not None,
        "normal_relight": relight_report,
        "hair": hair_report,
        "clothing": cloth_report,
        "body_skin": body_report,
        "identity_check": {
            "final_faces": len(final_faces),
            "stable_landmark_drift": enforced_drift,
            "geometry_landmark_drift": geometry_drift,
            "drift_check": "enforced_face_geometry" if face_geometry_applied else "observed_only_no_face_geometry",
            "structural_face_change": face_geometry_applied,
            "pass": identity_pass,
        },
        "quality_gate": {
            "identity": identity_pass,
            "texture": texture_pass,
            "semantic": semantic_pass,
            "normal": normal_pass,
            "change_budget": mean_delta <= 0.20,
            "pass": identity_pass and texture_pass and semantic_pass and normal_pass and mean_delta <= 0.20,
        },
        "mean_absolute_rgb_change": round(mean_delta, 7),
        "body_geometry_applied": bool(body_geometry_report.get("applied")),
        "body_geometry": body_geometry_report,
        "config": config,
    }
    return np.clip(rgb, 0, 1), report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("--config", help="JSON string or a JSON file")
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--debug-dir", help="Optional semantic-mask and normal-map QA directory")
    args = parser.parse_args()
    if args.config and Path(args.config).is_file():
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    else:
        config = json.loads(args.config) if args.config else {}
    rgb, metadata = read_rgb(args.input)
    config.pop("_debug_dir", None)
    result, report = retouch_professional(rgb, config, allow_restricted_research=False, debug_dir=args.debug_dir)
    save_rgb(args.output, result, metadata)
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "output": args.output, "faces": report["faces_detected"], "backend": report["semantic_backend"], "identity": report["identity_check"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
