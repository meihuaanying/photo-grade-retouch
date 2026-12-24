#!/usr/bin/env python3
"""Prepare pinned open models with verified resumable downloads and integrity checks.

Downloads:
- Grounding DINO & SAM2.1 at exact Hugging Face commit SHAs (all files SHA-256 verified).
- All four required MediaPipe models (face, pose, selfie multiclass, hair segmenter) SHA-256 verified.
- Big-LaMa from official Sanster/models release (MD5 + byte size verified, mirror fallback).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from download_utils import download_repo_files, download_verified, verify_file
from model_manifest import HF_MODELS, MEDIAPIPE_MODELS
from runtime_config import MODEL_HOME, MEDIAPIPE_MODEL_DIR, TOOL_HOME, hf_urls

os.environ.setdefault("TORCH_HOME", str(MODEL_HOME / "torch"))
os.environ.setdefault("HF_HOME", str(MODEL_HOME / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

REPOS = HF_MODELS


def download_repo(spec: dict) -> Path:
    folder = MODEL_HOME / spec["folder"]
    return download_repo_files(
        spec["files"],
        lambda filename: hf_urls(spec["repo"], spec["revision"], filename),
        folder,
    )


def mediapipe() -> None:
    MEDIAPIPE_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for filename, spec in MEDIAPIPE_MODELS.items():
        target = MEDIAPIPE_MODEL_DIR / filename
        download_verified(spec["url"], target, size=spec["size"], sha256=spec["sha256"], max_attempts=6)
        if not verify_file(target, size=spec["size"], sha256=spec["sha256"]):
            raise RuntimeError(f"MediaPipe model verification failed after download: {target}")
        print(f"MediaPipe model verified: {target}", flush=True)


def lama() -> None:
    from lama_engine import download_lama

    print(f"LaMa model: {download_lama()}", flush=True)


def verify_local_models() -> dict[str, bool]:
    """Fast offline check that every managed model exists and matches its pinned digest."""
    result: dict[str, bool] = {}
    for filename, spec in MEDIAPIPE_MODELS.items():
        result[f"mediapipe/{filename}"] = verify_file(MEDIAPIPE_MODEL_DIR / filename, size=spec["size"], sha256=spec["sha256"])
    for repo in HF_MODELS:
        for filename, (size, sha256) in repo["files"].items():
            result[f"{repo['folder']}/{filename}"] = verify_file(MODEL_HOME / repo["folder"] / filename, size=size, sha256=sha256)
    from lama_engine import MODEL_MD5, MODEL_PATH, MODEL_SIZE
    from lama_engine import _md5

    lama_ok = MODEL_PATH.is_file() and MODEL_PATH.stat().st_size == MODEL_SIZE and _md5(MODEL_PATH) == MODEL_MD5
    result["lama/big-lama.pt"] = lama_ok
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=["detection", "mediapipe", "lama", "all", "verify"], default="all")
    parser.add_argument("--python", default=sys.executable, help="Accepted for CLI compatibility; downloads run in this interpreter")
    args = parser.parse_args()
    for folder in [MODEL_HOME, MODEL_HOME / "torch", MEDIAPIPE_MODEL_DIR]:
        folder.mkdir(parents=True, exist_ok=True)
    if args.target == "verify":
        status = verify_local_models()
        for name, ok in status.items():
            print(f"{'OK' if ok else 'MISSING_OR_INVALID'}  {name}")
        raise SystemExit(0 if all(status.values()) else 1)
    if args.target in {"detection", "all"}:
        for repo_spec in HF_MODELS:
            download_repo(repo_spec)
    if args.target in {"mediapipe", "all"}:
        mediapipe()
    if args.target in {"lama", "all"}:
        lama()
    print("Model preparation completed", flush=True)
