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

from runtime_config import TOOL_HOME
MODEL_PATH = TOOL_HOME / "models" / "lama" / "big-lama.pt"
# Mirror of the IOPaint release asset; every download is still checked against the official MD5.
MODEL_URL = "https://hf-mirror.com/spaces/aryadytm/remove-photo-object/resolve/f00f2d12ada635f5f30f18ed74200ea89dd26631/assets/big-lama.pt"
MODEL_MD5 = "e3aa4aaa15225a33ec84f9f4bc47e500"


def _md5(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "md5").hexdigest()


def download_lama() -> Path:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.exists():
        digest = _md5(MODEL_PATH)
        if digest == MODEL_MD5:
            return MODEL_PATH
        raise RuntimeError(f"Existing LaMa model has an unexpected MD5: {MODEL_PATH}")
    temporary = MODEL_PATH.with_suffix(".download")
    url = os.environ.get("LAMA_MODEL_URL", MODEL_URL)
    if temporary.exists() and _md5(temporary) == MODEL_MD5:
        temporary.replace(MODEL_PATH)
        return MODEL_PATH
    for attempt in range(1, 9):
        existing = temporary.stat().st_size if temporary.exists() else 0
        headers = {"Range": f"bytes={existing}-"} if existing else {}
        try:
            with requests.get(url, stream=True, headers=headers, timeout=(20, 120)) as response:
                response.raise_for_status()
                # A 200 response ignores Range and must replace, not append to, the partial file.
                append = bool(existing and response.status_code == 206)
                if append and not response.headers.get("Content-Range", "").startswith(f"bytes {existing}-"):
                    raise RuntimeError("Mirror returned an invalid Content-Range")
                with temporary.open("ab" if append else "wb") as handle:
                    for chunk in response.iter_content(1024 * 1024):
                        if chunk:
                            handle.write(chunk)
            break
        except (requests.RequestException, OSError, RuntimeError) as exc:
            print(f"LaMa download attempt {attempt}/8 interrupted: {exc}", flush=True)
            if attempt == 8:
                raise
            time.sleep(min(15, attempt * 2))
    digest = _md5(temporary)
    if digest != MODEL_MD5:
        raise RuntimeError(f"LaMa model MD5 mismatch: {digest}; partial file retained at {temporary}")
    temporary.replace(MODEL_PATH)
    return MODEL_PATH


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
