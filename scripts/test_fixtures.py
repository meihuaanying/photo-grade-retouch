#!/usr/bin/env python3
"""Fetch public Apache-2.0 MediaPipe test images into a local test cache for self-tests only.

Fixtures are NEVER written into the skill directory or git repository, and are never user photos.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from download_utils import download_verified
from model_manifest import FIXTURE_IMAGES
from runtime_config import TOOL_HOME


def default_fixture_dir() -> Path:
    return TOOL_HOME / "self-test" / "fixtures_official"


def ensure_fixture(name: str, cache_dir: Path | None = None) -> Path:
    if name not in FIXTURE_IMAGES:
        raise ValueError(f"Unknown fixture {name!r}; available: {sorted(FIXTURE_IMAGES)}")
    spec = FIXTURE_IMAGES[name]
    directory = Path(cache_dir) if cache_dir else default_fixture_dir()
    target = directory / spec["filename"]
    return download_verified(
        spec["url"],
        target,
        sha256=spec["sha256"],
        replace_invalid=True,
        timeout=(20.0, 60.0),
        max_attempts=5,
    )


def ensure_fixtures(names: list[str] | None = None, cache_dir: Path | None = None) -> dict[str, Path]:
    return {name: ensure_fixture(name, cache_dir) for name in (names or list(FIXTURE_IMAGES))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--names", default="", help="Comma-separated fixture names; default downloads all")
    parser.add_argument("--cache-dir", type=Path, default=None)
    args = parser.parse_args()
    names = [v.strip() for v in args.names.split(",") if v.strip()] or None
    paths = ensure_fixtures(names, args.cache_dir)
    print(json.dumps({k: str(v) for k, v in paths.items()}, ensure_ascii=False, indent=2))
