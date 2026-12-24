#!/usr/bin/env python3
"""Prepare pinned open models with resumable downloads and integrity checks."""
from __future__ import annotations

import argparse
import hashlib
import os
import time
import urllib.request
from pathlib import Path
from urllib.parse import quote

import requests

from runtime_config import TOOL_HOME
MODEL_HOME = TOOL_HOME / "models"
TORCH_HOME = MODEL_HOME / "torch"
MEDIAPIPE_HOME = MODEL_HOME / "mediapipe"
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
os.environ["TORCH_HOME"] = str(TORCH_HOME)
os.environ.setdefault("HF_HOME", str(MODEL_HOME / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

# Revisions and LFS hashes are pinned so an interrupted or replaced download is never loaded.
REPOS = [
    {
        "repo": "IDEA-Research/grounding-dino-tiny",
        "revision": "a2bb814dd30d776dcf7e30523b00659f4f141c71",
        "folder": "grounding-dino-tiny",
        "files": {
            "config.json": (1644, None),
            "preprocessor_config.json": (457, None),
            "tokenizer_config.json": (1237, None),
            "tokenizer.json": (711396, None),
            "vocab.txt": (231508, None),
            "special_tokens_map.json": (125, None),
            "added_tokens.json": (82, None),
            "model.safetensors": (689359096, "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3"),
        },
    },
    {
        "repo": "facebook/sam2.1-hiera-base-plus",
        "revision": "b7320756a13354e7530a63935656d35b2f91a290",
        "folder": "sam2.1-hiera-base-plus",
        "files": {
            "config.json": (5705, None),
            "preprocessor_config.json": (683, None),
            "processor_config.json": (95, None),
            "video_preprocessor_config.json": (705, None),
            "model.safetensors": (323476296, "2012733a0de5d03efd1bba550a2847c4551be9ef2e0d497c83074df66189f780"),
        },
    },
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def valid_file(path: Path, size: int, sha256: str | None) -> bool:
    if not path.is_file() or path.stat().st_size != size:
        return False
    return sha256 is None or sha256_file(path) == sha256


def download_file(repo: str, revision: str, filename: str, target: Path, size: int, sha256: str | None) -> Path:
    if target.exists():
        if valid_file(target, size, sha256):
            print(f"Verified {target.name}: {target}", flush=True)
            return target
        raise RuntimeError(f"Existing model file failed validation; move it aside before retrying: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    if partial.exists() and valid_file(partial, size, sha256):
        partial.replace(target)
        print(f"Verified resumed file: {target}", flush=True)
        return target
    if partial.exists() and partial.stat().st_size > size:
        raise RuntimeError(f"Partial file is larger than expected; move it aside before retrying: {partial}")
    url = f"{HF_ENDPOINT}/{repo}/resolve/{revision}/{quote(filename)}"
    for attempt in range(1, 9):
        existing = partial.stat().st_size if partial.exists() else 0
        headers = {"Range": f"bytes={existing}-"} if existing else {}
        try:
            with requests.get(url, stream=True, headers=headers, timeout=(20, 120)) as response:
                if response.status_code == 416 and existing == size:
                    break
                response.raise_for_status()
                append = bool(existing and response.status_code == 206)
                if append:
                    content_range = response.headers.get("Content-Range", "")
                    if not content_range.startswith(f"bytes {existing}-"):
                        raise RuntimeError(f"Unexpected Content-Range: {content_range}")
                mode = "ab" if append else "wb"
                written = existing if append else 0
                next_report = written + 32 * 1024 * 1024
                with partial.open(mode) as handle:
                    for chunk in response.iter_content(1024 * 1024):
                        if not chunk:
                            continue
                        handle.write(chunk)
                        written += len(chunk)
                        if written >= next_report:
                            print(f"{target.name}: {written}/{size} bytes", flush=True)
                            next_report = written + 32 * 1024 * 1024
            break
        except (requests.RequestException, OSError, RuntimeError) as exc:
            print(f"Download attempt {attempt}/8 interrupted for {target.name}: {exc}", flush=True)
            if attempt == 8:
                raise
            time.sleep(min(15, attempt * 2))
    if not valid_file(partial, size, sha256):
        actual_size = partial.stat().st_size if partial.exists() else -1
        actual_hash = sha256_file(partial) if partial.exists() and actual_size == size else "not-calculated"
        raise RuntimeError(f"Incomplete or corrupt download: {partial}; size={actual_size}/{size}; sha256={actual_hash}")
    partial.replace(target)
    print(f"Downloaded and verified {target.name}: {target}", flush=True)
    return target


def download_repo(spec: dict) -> Path:
    folder = MODEL_HOME / spec["folder"]
    for filename, (size, sha256) in spec["files"].items():
        download_file(spec["repo"], spec["revision"], filename, folder / filename, size, sha256)
    print(f"Model ready: {spec['repo']} -> {folder}", flush=True)
    return folder


def mediapipe() -> None:
    MEDIAPIPE_HOME.mkdir(parents=True, exist_ok=True)
    models = {
        "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "pose_landmarker_lite.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
    }
    for filename, url in models.items():
        target = MEDIAPIPE_HOME / filename
        if not target.exists():
            urllib.request.urlretrieve(url, target)
        print(f"MediaPipe model: {target}", flush=True)


def lama() -> None:
    from lama_engine import download_lama

    print(f"LaMa model: {download_lama()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=["detection", "mediapipe", "lama", "all"], default="all")
    parser.add_argument("--python", default=None, help="Reserved for command compatibility")
    args = parser.parse_args()
    for folder in [MODEL_HOME, TORCH_HOME, MEDIAPIPE_HOME]:
        folder.mkdir(parents=True, exist_ok=True)
    if args.target in {"detection", "all"}:
        for repo_spec in REPOS:
            download_repo(repo_spec)
    if args.target in {"mediapipe", "all"}:
        mediapipe()
    if args.target in {"lama", "all"}:
        lama()
    print("Model preparation completed", flush=True)
