#!/usr/bin/env python3
"""Robust verified downloads: streaming chunks, resumable .part files, strict hash+size gate, atomic rename.

Safety invariants:
- TLS certificate verification is always enabled (never pass verify=False).
- A Range resume is appended ONLY on HTTP 206 with a matching Content-Range start offset.
  If the server replies 200 to a Range request, the .part file is rewritten from byte 0.
- Integrity (SHA-256 or MD5 + exact byte size) is verified on the complete .part file BEFORE os.replace.
"""
from __future__ import annotations

import hashlib
import os
import random
import shutil
import time
from typing import Any
from pathlib import Path
from typing import Iterable

import requests


class DownloadError(RuntimeError):
    pass


def hash_file(path: str | Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path: str | Path, *, size: int | None = None, sha256: str | None = None, md5: str | None = None) -> bool:
    path = Path(path)
    if not path.is_file():
        return False
    if size is not None and path.stat().st_size != size:
        return False
    if sha256 and hash_file(path, "sha256") != sha256.lower():
        return False
    if md5 and hash_file(path, "md5") != md5.lower():
        return False
    return True


def download_verified(
    url: str,
    target: str | Path,
    *,
    size: int | None = None,
    sha256: str | None = None,
    md5: str | None = None,
    fallback_urls: Iterable[str] = (),
    timeout: tuple[float, float] = (20.0, 90.0),
    max_attempts: int = 6,
    chunk_size: int = 256 * 1024,
    replace_invalid: bool = False,
) -> Path:
    target = Path(target)
    if verify_file(target, size=size, sha256=sha256, md5=md5):
        return target
    if target.exists():
        if replace_invalid:
            target.unlink()
        else:
            raise DownloadError(
                f"Existing file failed size/hash verification: {target}. Move it aside or set replace_invalid=True."
            )
    if not sha256 and not md5:
        raise ValueError("download_verified requires a sha256 or md5 digest for integrity verification")

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")

    def write_probe() -> None:
        probe = target.parent / f".write-probe-{os.getpid()}"
        try:
            probe.write_bytes(b"ok")
        finally:
            probe.unlink(missing_ok=True)

    write_probe()
    if size is not None and partial.exists() and partial.stat().st_size > size:
        partial.unlink()
    if size is not None and partial.is_file() and partial.stat().st_size == size:
        if verify_file(partial, size=size, sha256=sha256, md5=md5):
            os.replace(partial, target)
            return target
        partial.unlink()
        raise DownloadError(f"Complete-size partial file has wrong digest; removed corrupt partial: {partial}")

    if size is not None:
        try:
            free = shutil.disk_usage(str(target.parent)).free
            needed = max(0, size - (partial.stat().st_size if partial.exists() else 0)) + 32 * 1024 * 1024
            if free < needed:
                raise DownloadError(f"Insufficient disk space for {target.name}: free={free}, needed>={needed}")
        except OSError:
            pass

    urls = [u for u in [url, *fallback_urls] if u]
    last_error = ""
    for attempt in range(1, max_attempts + 1):
        current_url = urls[(attempt - 1) % len(urls)]
        existing = partial.stat().st_size if partial.exists() else 0
        if size is not None and existing > size:
            partial.unlink(missing_ok=True)
            existing = 0
        headers = {"Range": f"bytes={existing}-"} if existing else {}
        try:
            with requests.get(current_url, stream=True, headers=headers, timeout=timeout, verify=True, allow_redirects=True) as response:
                if response.status_code == 416 and size is not None and existing == size:
                    if verify_file(partial, size=size, sha256=sha256, md5=md5):
                        os.replace(partial, target)
                        return target
                    partial.unlink(missing_ok=True)
                    raise DownloadError("Server returned 416 and local partial hash mismatched; restarting next attempt")
                response.raise_for_status()
                append = False
                if existing > 0:
                    if response.status_code == 206:
                        content_range = response.headers.get("Content-Range", "")
                        if not content_range.lower().replace(" ", "").startswith(f"bytes{existing}-"):
                            partial.unlink(missing_ok=True)
                            raise DownloadError(f"Invalid Content-Range for resume at {existing}: {content_range!r}")
                        append = True
                    elif response.status_code == 200:
                        # Server ignored Range: overwrite from byte 0, never append.
                        append = False
                        existing = 0
                    else:
                        raise DownloadError(f"Unexpected status {response.status_code} for ranged request")

                written = existing if append else 0
                mode = "ab" if append else "wb"
                with partial.open(mode) as handle:
                    for chunk in response.iter_content(chunk_size):
                        if not chunk:
                            continue
                        handle.write(chunk)
                        written += len(chunk)
                        if size is not None and written > size:
                            raise DownloadError(f"Downloaded more bytes than expected ({written} > {size})")

            actual_size = partial.stat().st_size if partial.exists() else 0
            if size is not None and actual_size != size:
                if size and actual_size > size:
                    partial.unlink(missing_ok=True)
                raise DownloadError(f"Truncated transfer for {target.name}: got {actual_size} of {size} bytes")
            if not verify_file(partial, size=size, sha256=sha256, md5=md5):
                partial.unlink(missing_ok=True)
                raise DownloadError(f"Checksum mismatch for {target.name} from {current_url}; partial discarded")
            os.replace(partial, target)
            return target
        except (requests.RequestException, OSError, DownloadError) as exc:
            last_error = f"attempt {attempt}/{max_attempts} via {current_url}: {exc}"
            print(f"[download] {target.name} {last_error}", flush=True)
            if attempt < max_attempts:
                time.sleep(min(20.0, 1.5 * (2 ** (attempt - 1))) + random.uniform(0, 0.8))

    raise DownloadError(f"Failed to download and verify {target.name} after {max_attempts} attempts. Last error: {last_error}")


def download_repo_files(
    files: dict[str, tuple[int, str]],
    urls_for: Any,
    folder: str | Path,
    *,
    max_attempts: int = 6,
) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for filename, (size, sha256) in files.items():
        urls = list(urls_for(filename))
        download_verified(
            urls[0],
            folder / filename,
            size=size,
            sha256=sha256,
            fallback_urls=urls[1:],
            max_attempts=max_attempts,
            chunk_size=1024 * 1024,
        )
    return folder
