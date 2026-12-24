#!/usr/bin/env python3
"""Conservative portrait retouching with bounded, deterministic adjustments."""
from __future__ import annotations

import argparse
import json
import urllib.request
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from color_engine import read_rgb, save_rgb

from runtime_config import TOOL_HOME
FACE_MODEL = TOOL_HOME / "models" / "mediapipe" / "face_landmarker.task"
POSE_MODEL = TOOL_HOME / "models" / "mediapipe" / "pose_landmarker_lite.task"
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78, 191, 80, 81, 82, 13, 312, 311, 310, 415]
DEFAULTS = {"blemish": 0.35, "smoothing": 0.24, "even_tone": 0.18, "brightness": 0.0, "face_slim": 0.0, "body_slim": 0.0, "texture": 0.78}


def ensure_model(path: Path, url: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    return path


def detection_pixels(rgb: np.ndarray, max_side: int = 1600) -> tuple[np.ndarray, int, int]:
    h, w = rgb.shape[:2]
    data = np.round(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    scale = min(1.0, max_side / max(h, w))
    if scale < 1:
        data = cv2.resize(data, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return data, h, w


@lru_cache(maxsize=2)
def legacy_detector(pose: bool):
    if pose:
        return mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1, enable_segmentation=False)
    return mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=5, refine_landmarks=True, min_detection_confidence=0.45)


@lru_cache(maxsize=2)
def task_detector(pose: bool):
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    if pose:
        model = ensure_model(POSE_MODEL, "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task")
        options = vision.PoseLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(model)), running_mode=vision.RunningMode.IMAGE, num_poses=1)
        return vision.PoseLandmarker.create_from_options(options)
    model = ensure_model(FACE_MODEL, "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task")
    options = vision.FaceLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(model)), running_mode=vision.RunningMode.IMAGE, num_faces=5, min_face_detection_confidence=0.45)
    return vision.FaceLandmarker.create_from_options(options)


def landmarks_from_legacy(rgb: np.ndarray, pose: bool = False) -> list[list[tuple[float, float]]]:
    data, h, w = detection_pixels(rgb)
    result = legacy_detector(pose).process(data)
    if pose:
        if not result.pose_landmarks:
            return []
        return [[(p.x * w, p.y * h) for p in result.pose_landmarks.landmark]]
    if not result.multi_face_landmarks:
        return []
    return [[(p.x * w, p.y * h) for p in face.landmark] for face in result.multi_face_landmarks]


def landmarks_from_tasks(rgb: np.ndarray, pose: bool = False) -> list[list[tuple[float, float]]]:
    data, h, w = detection_pixels(rgb)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=data)
    result = task_detector(pose).detect(mp_image)
    if pose:
        return [[(p.x * w, p.y * h) for p in item] for item in result.pose_landmarks]
    return [[(p.x * w, p.y * h) for p in item] for item in result.face_landmarks]


def _face_box(points: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _dedupe_faces(faces: list[list[tuple[float, float]]], iou_threshold: float = 0.35) -> list[list[tuple[float, float]]]:
    def area(points: list[tuple[float, float]]) -> float:
        box = _face_box(points)
        return (box[2] - box[0]) * (box[3] - box[1])

    kept: list[list[tuple[float, float]]] = []
    for points in sorted(faces, key=area, reverse=True):
        box = _face_box(points)
        if any(_box_iou(box, _face_box(other)) > iou_threshold for other in kept):
            continue
        kept.append(points)
    return kept


def _skin_ratio(rgb: np.ndarray, points: list[tuple[float, float]]) -> float:
    h, w = rgb.shape[:2]
    face_mask = polygon_mask((h, w), points, FACE_OVAL)
    total = int((face_mask > 0).sum())
    if not total:
        return 0.0
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    skin = (face_mask > 0) & (ycrcb[..., 1] > 0.50) & (ycrcb[..., 1] < 0.74) & (ycrcb[..., 2] > 0.30) & (ycrcb[..., 2] < 0.61) & (hsv[..., 1] > 0.06)
    return float(skin.sum()) / float(total)


def _whole_frame(rgb: np.ndarray) -> list[list[tuple[float, float]]]:
    return landmarks_from_legacy(rgb, False) if hasattr(mp, "solutions") else landmarks_from_tasks(rgb, False)


def _tile_faces(rgb: np.ndarray, grid: int, overlap: float = 0.2) -> list[list[tuple[float, float]]]:
    height, width = rgb.shape[:2]
    th, tw = height / grid, width / grid
    found: list[list[tuple[float, float]]] = []
    for gy in range(grid):
        for gx in range(grid):
            y0 = max(0, int(gy * th - th * overlap))
            y1 = min(height, int((gy + 1) * th + th * overlap))
            x0 = max(0, int(gx * tw - tw * overlap))
            x1 = min(width, int((gx + 1) * tw + tw * overlap))
            crop = np.ascontiguousarray(rgb[y0:y1, x0:x1])
            for points in _whole_frame(crop):
                found.append([(x + x0, y + y0) for x, y in points])
    return found


def _accept(rgb: np.ndarray, faces: list[list[tuple[float, float]]], min_face_px: int, min_skin_ratio: float) -> list[list[tuple[float, float]]]:
    accepted = []
    for points in _dedupe_faces(faces):
        box = _face_box(points)
        if box[2] - box[0] < min_face_px:
            continue
        if _skin_ratio(rgb, points) < min_skin_ratio:
            continue
        accepted.append(points)
    return accepted


def detect_faces(rgb: np.ndarray, max_side: int = 1600, tile_grids: tuple[int, ...] = (3, 4), min_face_px: int = 24, min_skin_ratio: float = 0.10, return_mode: bool = False):
    """Detect faces on the whole frame first; only when nothing is found, retry on overlapping tiles.

    Small or off-centre faces in wide shots are frequently missed by the whole-frame detector.
    Tile retries are filtered by face size and skin ratio so props and backgrounds are not retouched.
    A strict profile is the last resort: the landmark model misses left-facing profiles but finds the
    same face when the frame is mirrored, so the mirrored frame is tried and the points mapped back.
    """
    faces = _whole_frame(rgb)
    if faces:
        return (faces, "whole") if return_mode else faces
    for grid in tile_grids:
        accepted = _accept(rgb, _tile_faces(rgb, grid), min_face_px, min_skin_ratio)
        if accepted:
            return (accepted, f"tile{grid}") if return_mode else accepted
    width = rgb.shape[1]
    mirrored = np.ascontiguousarray(rgb[:, ::-1])
    mapped = [[(width - 1 - x, y) for x, y in points] for points in _whole_frame(mirrored)]
    accepted = _accept(rgb, mapped, min_face_px, min_skin_ratio)
    if accepted:
        return (accepted, "mirror") if return_mode else accepted
    for grid in tile_grids:
        found = [[(width - 1 - x, y) for x, y in points] for points in _tile_faces(mirrored, grid)]
        accepted = _accept(rgb, found, min_face_px, min_skin_ratio)
        if accepted:
            return (accepted, f"mirror-tile{grid}") if return_mode else accepted
    return ([], "none") if return_mode else []


def detect_landmarks(rgb: np.ndarray, pose: bool = False) -> list[list[tuple[float, float]]]:
    if pose:
        if hasattr(mp, "solutions"):
            return landmarks_from_legacy(rgb, True)
        return landmarks_from_tasks(rgb, True)
    return detect_faces(rgb)


def polygon_mask(shape: tuple[int, int], points: list[tuple[float, float]], indices: list[int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    pts = np.array([[round(points[i][0]), round(points[i][1])] for i in indices if i < len(points)], dtype=np.int32)
    if len(pts) >= 3:
        cv2.fillPoly(mask, [pts], 255)
    return mask


def slim_face(rgb: np.ndarray, faces: list[list[tuple[float, float]]], amount: float) -> np.ndarray:
    if amount <= 0:
        return rgb
    h, w = rgb.shape[:2]
    map_x, map_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    blend = np.zeros((h, w), np.float32)
    for points in faces:
        if len(points) < 468:
            continue
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        face_w = max(xs) - min(xs)
        center_x = (points[1][0] + points[152][0]) / 2 if len(points) > 152 else sum(xs) / len(xs)
        max_shift = face_w * min(amount, 1) * 0.016
        for index in [93, 132, 58, 172, 323, 361, 288, 397]:
            x, y = points[index]
            direction = 1 if x < center_x else -1
            shift = direction * max_shift
            radius_x = max(face_w * 0.18, 1)
            radius_y = max((max(ys) - min(ys)) * 0.16, 1)
            weight = np.exp(-(((np.arange(w, dtype=np.float32)[None, :] - x) / radius_x) ** 2 + ((np.arange(h, dtype=np.float32)[:, None] - y) / radius_y) ** 2) * 2)
            map_x -= shift * weight
        oval = polygon_mask((h, w), points, FACE_OVAL)
        _, _, bw, bh = cv2.boundingRect(oval)
        soft = cv2.GaussianBlur(oval.astype(np.float32) / 255.0, (0, 0), max(3.0, max(bw, bh) * 0.12))
        blend = np.maximum(blend, soft)
    if not blend.any():
        return rgb
    warped = cv2.remap(rgb, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    alpha = np.clip(blend, 0, 1)[..., None]
    return np.ascontiguousarray(rgb * (1 - alpha) + warped * alpha, dtype=np.float32)


def slim_body(rgb: np.ndarray, poses: list[list[tuple[float, float]]], amount: float) -> np.ndarray:
    if amount <= 0 or not poses:
        return rgb
    points = poses[0]
    if len(points) < 25:
        return rgb
    required = [11, 12, 23, 24]
    if any(i >= len(points) for i in required):
        return rgb
    ls, rs, lh, rh = [points[i] for i in required]
    if not (0 <= ls[1] < rgb.shape[0] and 0 <= rs[1] < rgb.shape[0] and 0 <= lh[1] < rgb.shape[0] and 0 <= rh[1] < rgb.shape[0]):
        return rgb
    shoulder_mid = (np.array(ls) + np.array(rs)) / 2
    hip_mid = (np.array(lh) + np.array(rh)) / 2
    torso_h = float(np.linalg.norm(hip_mid - shoulder_mid))
    waist_w = float(abs(lh[0] - rh[0]))
    if torso_h < 20 or waist_w < 10:
        return rgb
    center_x, center_y = hip_mid[0], hip_mid[1] - torso_h * 0.22
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    weight_x = np.exp(-((xx - center_x) / max(waist_w * 1.25, 1)) ** 4)
    weight_y = np.exp(-((yy - center_y) / max(torso_h * 0.18, 1)) ** 4)
    strength = min(amount, 1) * 0.035
    map_x = center_x + (xx - center_x) * (1 + strength * weight_x * weight_y)
    return cv2.remap(rgb, map_x.astype(np.float32), yy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)


def _clean_skin(skin: np.ndarray, lum: np.ndarray, scale: float) -> np.ndarray:
    """Keep only the face's own skin area.

    The colour test alone also accepts warm dark hair and props next to the face, and a hard
    binary mask makes the brightness and tone lift visible as a patch. This keeps the largest
    connected area, drops pixels much darker than the face's own skin, removes hair strands with
    a small opening and returns a feathered 0..1 mask.
    """
    mask = skin.astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count > 2:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = (labels == largest).astype(np.uint8)
    if int(mask.sum()) > 200:
        median = float(np.median(lum[mask > 0]))
        mask[lum < median * 0.55] = 0
    size = max(3, int(round(3 * scale)) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), max(1.5, 3.0 * scale))
    return np.clip(soft, 0, 1)


def retouch_face(rgb: np.ndarray, points: list[tuple[float, float]], config: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    h, w = rgb.shape[:2]
    face_mask = polygon_mask((h, w), points, FACE_OVAL)
    exclude = polygon_mask((h, w), points, LEFT_EYE) | polygon_mask((h, w), points, RIGHT_EYE) | polygon_mask((h, w), points, LIPS)
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    skin = ((face_mask > 0) & (exclude == 0) & (ycrcb[..., 1] > 0.50) & (ycrcb[..., 1] < 0.74) & (ycrcb[..., 2] > 0.30) & (ycrcb[..., 2] < 0.61) & (hsv[..., 1] > 0.06))
    x, y, bw, bh = cv2.boundingRect(face_mask)
    pad = round(max(bw, bh) * 0.08)
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad)
    if x1 - x0 < 24 or y1 - y0 < 24 or skin.sum() < 100:
        return rgb, {"blemishes": 0, "skin_pixels": 0, "skipped": True}
    crop = rgb[y0:y1, x0:x1].copy()
    scale = max(crop.shape[:2]) / 600
    skin_crop = _clean_skin(skin[y0:y1, x0:x1], ycrcb[y0:y1, x0:x1, 0], scale)
    skin_hard = skin_crop > 0.5
    gray = np.round(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) * 255).astype(np.uint8)
    kernel_size = max(3, round(7 * scale) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    candidates = ((blackhat > max(5, 13 - config["blemish"] * 10)) & skin_hard).astype(np.uint8) * 255
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidates, 8)
    blemish_mask = np.zeros_like(candidates)
    min_area = max(2, round(2 * scale * scale))
    max_area = max(30, round(100 * scale * scale))
    kept = 0
    for index in range(1, count):
        area = stats[index, cv2.CC_STAT_AREA]
        if min_area <= area <= max_area:
            blemish_mask[labels == index] = 255
            kept += 1
    kept = min(kept, 100)
    if cv2.countNonZero(blemish_mask):
        source8 = np.round(crop * 255).astype(np.uint8)
        repaired = cv2.inpaint(source8, blemish_mask, max(2, 3 * scale), cv2.INPAINT_TELEA).astype(np.float32) / 255
        alpha = cv2.GaussianBlur((blemish_mask > 0).astype(np.float32), (0, 0), 0.8)[..., None] * min(config["blemish"], 1)
        crop = crop * (1 - alpha) + repaired * alpha

    smoothing = min(config["smoothing"], 0.75)
    if smoothing > 0:
        smooth = cv2.bilateralFilter(crop, 0, 0.055 + smoothing * 0.035, max(2.0, 4.0 * scale))
        detail = crop - cv2.GaussianBlur(crop, (0, 0), max(0.8, 1.2 * scale))
        smooth = np.clip(smooth + detail * config["texture"], 0, 1)
        alpha = skin_crop[..., None] * smoothing
        crop = crop * (1 - alpha) + smooth * alpha

    even_tone = min(config["even_tone"], 0.65)
    brightness = float(np.clip(config["brightness"], -0.25, 0.25))
    if even_tone or brightness:
        lab = cv2.cvtColor(np.clip(crop, 0, 1), cv2.COLOR_RGB2LAB)
        for channel in (1, 2):
            averaged = cv2.GaussianBlur(lab[..., channel], (0, 0), max(3.0, 9.0 * scale))
            lab[..., channel] += (averaged - lab[..., channel]) * even_tone * skin_crop
        lab[..., 0] += brightness * 100 * skin_crop
        toned = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        alpha = skin_crop[..., None]
        crop = crop * (1 - alpha) + toned * alpha
    rgb = rgb.copy()
    rgb[y0:y1, x0:x1] = np.clip(crop, 0, 1)
    return rgb, {"blemishes": kept, "skin_pixels": int(skin_hard.sum()), "skipped": False}


def retouch(rgb: np.ndarray, overrides: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    overrides = overrides or {}
    if str(overrides.get("engine", "")).lower() in {"professional", "pro", "professional-natural"}:
        from portrait_pro_engine import retouch_professional
        return retouch_professional(rgb, overrides)
    config = dict(DEFAULTS)
    config.update(overrides)
    faces = detect_landmarks(rgb)
    result = slim_face(rgb, faces, float(config["face_slim"]))
    poses = detect_landmarks(result, pose=True) if config["body_slim"] > 0 else []
    result = slim_body(result, poses, float(config["body_slim"]))
    mode = "whole"
    if config["face_slim"] or config["body_slim"]:
        faces, mode = detect_faces(result, return_mode=True)
    reports = []
    for points in faces:
        result, report = retouch_face(result, points, config)
        reports.append(report)
    boxes = [[round(value, 1) for value in _face_box(points)] for points in faces]
    return result, {"faces_detected": len(faces), "faces": reports, "face_boxes": boxes, "detect_mode": mode, "body_geometry_applied": bool(poses and config["body_slim"] > 0), "config": config}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("--config")
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    rgb, metadata = read_rgb(args.input)
    config = json.loads(Path(args.config).read_text(encoding="utf-8")) if args.config else {}
    result, report = retouch(rgb, config)
    save_rgb(args.output, result, metadata)
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "output": args.output, "faces": report["faces_detected"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
