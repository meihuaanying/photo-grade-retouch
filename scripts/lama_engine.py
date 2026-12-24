#!/usr/bin/env python3
"""Lightweight local Big-LaMa inference using the model distributed by IOPaint."""
from __future__ import annotations

import hashlib
import os
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import requests

from runtime_config import MODEL_HOME
from download_utils import download_verified
from model_manifest import LAMA_MODEL

MODEL_PATH = MODEL_HOME / "lama" / "big-lama.pt"
MODEL_URL = LAMA_MODEL["url"]
MODEL_FALLBACK_URLS = LAMA_MODEL["fallback_urls"]
MODEL_MD5 = LAMA_MODEL["md5"]
MODEL_SIZE = LAMA_MODEL["size"]


def _md5(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "md5").hexdigest()


def download_lama() -> Path:
    url = os.environ.get("LAMA_MODEL_URL", MODEL_URL)
    fallbacks = [] if os.environ.get("LAMA_MODEL_URL") else list(MODEL_FALLBACK_URLS)
    return download_verified(
        url,
        MODEL_PATH,
        size=MODEL_SIZE,
        md5=MODEL_MD5,
        fallback_urls=fallbacks,
        timeout=(20.0, 120.0),
        max_attempts=8,
        chunk_size=1024 * 1024,
    )


@lru_cache(maxsize=1)
def load_lama():
    import torch

    path = download_lama()
    device = "cuda" if torch.cuda.is_available() and os.environ.get("PHOTO_CPU") != "1" else "cpu"
    model = torch.jit.load(str(path), map_location="cpu").to(device).eval()
    return model, device


def _infer_crop(model, device: str, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    import torch

    h, w = rgb.shape[:2]
    pad_h, pad_w = (-h) % 8, (-w) % 8
    image = cv2.copyMakeBorder(rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    mask = cv2.copyMakeBorder(mask, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    image_tensor = torch.from_numpy(image.transpose(2, 0, 1)[None].astype(np.float32)).to(device)
    mask_tensor = torch.from_numpy((mask > 0)[None, None].astype(np.float32)).to(device)
    with torch.inference_mode():
        result = model(image_tensor, mask_tensor)
    output = result[0].permute(1, 2, 0).detach().float().cpu().numpy()[:h, :w]
    return np.clip(output, 0, 1)


def inpaint(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Remove masked objects in contextual crops, preserving unmasked full-resolution pixels."""
    import torch

    if rgb.ndim != 3 or rgb.shape[:2] != mask.shape:
        raise ValueError("RGB image and single-channel mask must have matching dimensions")
    result = np.clip(rgb, 0, 1).astype(np.float32).copy()
    mask_u8 = (mask > 0).astype(np.uint8)
    if not mask_u8.any():
        return result
    model, device = load_lama()
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, 8)
    height, width = mask_u8.shape
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if area < 4:
            continue
        context = max(64, round(max(w, h) * 0.45))
        x0, y0 = max(0, x - context), max(0, y - context)
        x1, y1 = min(width, x + w + context), min(height, y + h + context)
        crop = result[y0:y1, x0:x1]
        crop_mask = (labels[y0:y1, x0:x1] == index).astype(np.uint8) * 255
        original_crop = crop.copy()
        original_mask = crop_mask.copy()
        scale = min(1.0, 1024 / max(crop.shape[:2]))
        if scale < 1:
            new_size = (round(crop.shape[1] * scale), round(crop.shape[0] * scale))
            crop = cv2.resize(crop, new_size, interpolation=cv2.INTER_AREA)
            crop_mask = cv2.resize(crop_mask, new_size, interpolation=cv2.INTER_NEAREST)
        try:
            repaired = _infer_crop(model, device, crop, crop_mask)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            smaller = (max(8, round(crop.shape[1] * 0.65 / 8) * 8), max(8, round(crop.shape[0] * 0.65 / 8) * 8))
            repaired = _infer_crop(model, device, cv2.resize(crop, smaller, interpolation=cv2.INTER_AREA), cv2.resize(crop_mask, smaller, interpolation=cv2.INTER_NEAREST))
        if repaired.shape[:2] != original_crop.shape[:2]:
            repaired = cv2.resize(repaired, (original_crop.shape[1], original_crop.shape[0]), interpolation=cv2.INTER_CUBIC)
        alpha = cv2.GaussianBlur((original_mask > 0).astype(np.float32), (0, 0), 1.2)[..., None]
        alpha *= (original_mask > 0)[..., None]
        result[y0:y1, x0:x1] = original_crop * (1 - alpha) + repaired * alpha
    return np.clip(result, 0, 1)
