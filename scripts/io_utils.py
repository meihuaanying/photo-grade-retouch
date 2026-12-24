#!/usr/bin/env python3
"""Atomic file writes and hashing helpers shared by workflow, design and mask engines."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def atomic_write_bytes(path: str | Path, data: bytes, retries: int = 6) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(retries):
            try:
                os.replace(tmp, path)
                return path
            except PermissionError:
                if attempt == retries - 1:
                    raise
                time.sleep(0.12 * (attempt + 1))
    finally:
        tmp.unlink(missing_ok=True)
    return path


def atomic_write_text(path: str | Path, text: str, retries: int = 6) -> Path:
    return atomic_write_bytes(path, text.encode("utf-8"), retries=retries)


def atomic_write_json(path: str | Path, value: Any, retries: int = 6) -> Path:
    return atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2), retries=retries)


def atomic_save_pil(image: Any, path: str | Path, **kwargs: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=path.suffix or ".jpg", dir=str(path.parent))
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        image.save(tmp, **kwargs)
        for attempt in range(6):
            try:
                os.replace(tmp, path)
                return path
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.12 * (attempt + 1))
    finally:
        tmp.unlink(missing_ok=True)
    return path


def atomic_save_rgb(path: str | Path, arr: Any, **kwargs: Any) -> None:
    """Write an RGB numpy array atomically via color_engine.save_rgb into a sibling temp file."""
    from color_engine import save_rgb

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=path.suffix, dir=str(path.parent))
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        save_rgb(tmp, arr, **kwargs)
        for attempt in range(6):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.12 * (attempt + 1))
    finally:
        tmp.unlink(missing_ok=True)


def resolve_working_source(job_dir: str | Path, record: dict[str, Any]) -> Path:
    """Resolve the upright working image for a record; relative working_source paths resolve against job_dir."""
    job_dir = Path(job_dir).resolve()
    working = record.get("working_source")
    if working:
        candidate = Path(str(working))
        if not candidate.is_absolute():
            candidate = job_dir / candidate
        return candidate.resolve()
    return Path(str(record["source"])).resolve()


def file_fingerprint(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    return {"path": str(path.resolve()), "size": path.stat().st_size, "sha256": sha256_file(path)}
