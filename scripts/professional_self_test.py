#!/usr/bin/env python3
"""Public-image regression for the professional preview workflow; never finalizes photos."""
from __future__ import annotations

import argparse
import json
import shutil
import time
import uuid
from pathlib import Path

from color_engine import read_rgb, save_rgb
from photo_workflow import finalize, propose, scan
from portrait_pro_engine import retouch_professional
from runtime_config import TOOL_HOME
from test_fixtures import ensure_fixture


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=None, help="Public test portrait (default: official fixture portrait.jpg)")
    parser.add_argument("--out", default=None, help="New self-test directory (default: TOOL_HOME/self-test/prof_<ts>)")
    args = parser.parse_args()
    source = Path(args.input) if args.input else ensure_fixture("portrait")
    root = Path(args.out) if args.out else Path(TOOL_HOME) / "self-test" / f"prof_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    require(source.is_file(), f"Missing public input: {source}")
    require(not root.exists(), f"Self-test output already exists: {root}")
    input_dir = root / "input"
    input_dir.mkdir(parents=True)
    copied = input_dir / "公开测试人像.png"
    if source.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}:
        shutil.copy2(source, copied)
    else:
        save_rgb(copied, read_rgb(source)[0])

    job = input_dir / "_专业回归任务"
    scan(input_dir, job, workflow_version=1)

    scheme = {
        "id": "professional-natural",
        "name": "公开图专业自然回归",
        "description": "仅验证流程，不进入用户确认或批量出片",
        "grade": {},
        "retouch": {
            "engine": "professional",
            "semantic": "auto",
            "face_slim": 0,
            "nose_slim": 0,
            "eye_enlarge": 0,
            "body_slim": 0,
            "normal_relight": 0,
        },
    }
    schemes = root / "schemes.json"
    schemes.write_text(json.dumps({"schemes": [scheme]}, ensure_ascii=False, indent=2), encoding="utf-8")
    propose(job, schemes)
    data = json.loads((job / "proposals.json").read_text(encoding="utf-8"))
    item = data["schemes"][0]
    previews = item.get("retouch_previews") or []
    require(len(previews) == 1, f"Professional preview report was not written (got {len(previews)})")
    report = previews[0]["report"]
    require(report.get("quality_gate", {}).get("pass") is True, "Professional preview quality gate failed")
    require(str(report.get("semantic_backend", "")).startswith("mediapipe"), "Production auto selected a non-MediaPipe backend")
    require((report.get("semantic_details") or {}).get("refined_face_crops", 0) >= 1, "Face crop refinement did not run")
    require((job / "job.json").is_file(), "Job file missing")
    job_data = json.loads((job / "job.json").read_text(encoding="utf-8"))
    require(job_data.get("status") == "awaiting_selection", "Preview did not stop at selection gate")
    require(not job_data.get("approved"), "Preview self-test bypassed approval gate")
    finalize_locked = False
    try:
        finalize(job)
    except RuntimeError as exc:
        finalize_locked = "locked" in str(exc).lower()
    require(finalize_locked, "Unapproved professional preview was not locked from finalization")

    # Regression: eye-only geometry must not be skipped when all other sliders are zero.
    rgb, metadata = read_rgb(copied)
    eye_result, eye_report = retouch_professional(rgb, {
        "semantic": "auto",
        "face_slim": 0,
        "nose_slim": 0,
        "body_slim": 0,
        "eye_enlarge": 0.15,
        "normal_relight": 0,
    })
    require(eye_report.get("geometry", {}).get("applied") is True, "Eye-only geometry was skipped")
    max_eye_shift = max((face.get("max_shift_px", 0) for face in eye_report.get("geometry", {}).get("faces", [])), default=0)
    require(max_eye_shift >= 0.05, f"Eye-only geometry is numerically negligible: {max_eye_shift}")
    require(eye_report.get("quality_gate", {}).get("pass") is True, "Eye-only regression quality gate failed")
    require(str(eye_report.get("semantic_backend", "")).startswith("mediapipe"), "Eye-only test selected a restricted research backend")
    save_rgb(root / "eye-only-regression.png", eye_result, metadata)

    summary = {
        "ok": True,
        "public_input": str(source),
        "preview_status": job_data.get("status"),
        "approval_preserved": not job_data.get("approved"),
        "finalize_lock_verified": finalize_locked,
        "preview_quality_gate": report.get("quality_gate"),
        "preview_semantic": report.get("semantic_backend"),
        "preview_semantic_details": report.get("semantic_details"),
        "eye_only_geometry": eye_report.get("geometry"),
        "eye_only_quality_gate": eye_report.get("quality_gate"),
        "finalized": False,
    }
    (root / "professional-regression.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
