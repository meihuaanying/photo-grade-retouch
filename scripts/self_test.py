#!/usr/bin/env python3
"""Deterministic smoke tests for the photo skill; never touches user photo folders."""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms

from color_engine import analyze_rgb, apply_grade, comparison, create_cube, read_rgb, save_rgb
from photo_workflow import approve, finalize, grade_for_record, load_job, propose, save_job, scan
from mask_engine import approve_masks
from metadata_engine import preserve_metadata, read_metadata, run_exiftool
from runtime_config import TOOL_HOME


def make_test_photo(path: Path, variant: int) -> None:
    h, w = 480, 640
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    rgb = np.broadcast_to(x, (h, w, 3)).copy()
    rgb[..., 0] = 0.18 + 0.50 * y[..., 0] + variant * 0.05
    rgb[..., 1] = 0.35 + 0.35 * x[..., 0]
    rgb[..., 2] = 0.62 - 0.25 * y[..., 0]
    cv2.rectangle(rgb, (50 + variant * 20, 80), (220 + variant * 20, 350), (0.85, 0.75, 0.60), -1)
    cv2.circle(rgb, (450, 230), 95, (0.30 + variant * 0.1, 0.55, 0.35), -1)
    cv2.line(rgb, (0, 390), (640, 390), (0.85, 0.85, 0.85), 4)
    save_rgb(path, rgb, quality=95)


def main(output_root: Path) -> None:
    root = output_root / ("自测_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    input_dir = root / "中文测试照片"
    input_dir.mkdir(parents=True)
    for index in range(3):
        make_test_photo(input_dir / f"测试照片_{index + 1}.jpg", index)
    metadata_source = input_dir / "测试照片_1.jpg"
    with Image.open(metadata_source) as im:
        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        im.save(metadata_source, quality=95, icc_profile=icc)
    run_exiftool([
        "-overwrite_original", "-EXIF:Make=Metadata Camera", "-EXIF:Model=Metadata Model X",
        "-EXIF:LensModel=Test 50mm F1.8", "-EXIF:DateTimeOriginal=2026:12:20 10:11:12",
        "-EXIF:OffsetTimeOriginal=+08:00", "-EXIF:ExposureTime=0.008", "-EXIF:FNumber=2.8",
        "-EXIF:ISO=200", "-EXIF:FocalLength=50", "-EXIF:FocalLengthIn35mmFormat=50",
        "-EXIF:ExposureProgram=Aperture priority", "-EXIF:ExposureCompensation=0.3",
        "-EXIF:MeteringMode=Multi-segment", "-EXIF:Flash=No flash", "-EXIF:WhiteBalance=Auto",
        "-EXIF:Artist=Metadata Test", "-EXIF:Copyright=Public synthetic test", "-EXIF:Orientation#=6",
        "-GPS:GPSLatitude=22.123456", "-GPS:GPSLatitudeRef=N", "-GPS:GPSLongitude=113.123456",
        "-GPS:GPSLongitudeRef=E", "-GPS:GPSAltitude=25.5", "-GPS:GPSAltitudeRef=0",
        "-XMP:Creator=Metadata Test", "-IPTC:Byline=Metadata Test", str(metadata_source),
    ])
    job_dir = input_dir / "豆包修图输出" / "测试任务"
    scan(input_dir, job_dir, workflow_version=1)
    _, job = load_job(job_dir)
    assert len(job["images"]) == 3 and all(r["status"] == "ready" for r in job["images"])
    schemes = {"schemes": [
        {"id": "natural", "name": "专业自然", "grade": {"exposure": 0.12, "contrast": 0.08, "vibrance": 0.06}, "retouch": {}},
        {"id": "fresh", "name": "高调清透", "grade": {"exposure": 0.24, "shadows": 0.18, "highlights": -0.12, "temperature": -0.04}, "retouch": {}},
    ]}
    scheme_file = root / "schemes.json"
    scheme_file.write_text(json.dumps(schemes, ensure_ascii=False, indent=2), encoding="utf-8")
    propose(job_dir, scheme_file)
    _, job = load_job(job_dir)
    try:
        finalize(job_dir)
        raise AssertionError("The approval gate did not block finalize")
    except RuntimeError as exc:
        assert "locked" in str(exc)
    mask_path = job_dir / "masks" / "test-mask.png"
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    mask = np.zeros((480, 640), dtype=np.uint8)
    cv2.rectangle(mask, (40, 60), (120, 180), 255, -1)
    mask_path.write_bytes(cv2.imencode(".png", mask)[1].tobytes())
    job["images"][0]["mask_path"] = "masks/test-mask.png"
    job["masks_approved"] = False
    save_job(job_dir, job)
    try:
        approve(job_dir, "natural", "自动化测试：未确认蒙版")
        raise AssertionError("The mask approval gate did not block scheme approval")
    except RuntimeError as exc:
        assert "masks have not been approved" in str(exc)
    approve_masks(job_dir, "自动化测试：确认清理蒙版")
    _, job = load_job(job_dir)
    assert job["masks_approved"] and job["status"] == "awaiting_selection"
    approve(job_dir, "natural", "自动化测试：确认专业自然方案")
    changed_source = Path(job["images"][0]["source"])
    original_bytes = changed_source.read_bytes()
    try:
        changed_source.write_bytes(original_bytes + b"post-approval-change")
        try:
            finalize(job_dir)
            raise AssertionError("Source changes after approval were not blocked")
        except RuntimeError as exc:
            assert "changed after approval" in str(exc)
    finally:
        changed_source.write_bytes(original_bytes)
    original_mask = mask_path.read_bytes()
    try:
        mask_path.write_bytes(original_mask + b"post-approval-mask-change")
        try:
            finalize(job_dir)
            raise AssertionError("Mask changes after approval were not blocked")
        except RuntimeError as exc:
            assert "changed after approval" in str(exc)
    finally:
        mask_path.write_bytes(original_mask)
    # Reapprove a color-only variation so this smoke test does not need a GPU inpainting model.
    _, job = load_job(job_dir)
    job["images"][0].pop("mask_path", None)
    job["masks_approved"] = False
    job["masks_confirmation"] = None
    save_job(job_dir, job)
    approve(job_dir, "natural", "自动化测试：重新确认无清理蒙版的调色方案")
    finalize(job_dir)
    _, job = load_job(job_dir)
    assert job["status"] == "completed"
    outputs = list((job_dir / "final").glob("*.jpg"))
    assert len(outputs) >= 3
    for record in job["images"]:
        original, _ = read_rgb(record["source"])
        final, _ = read_rgb(job_dir / record["final_output"])
        assert original.shape == final.shape
        assert np.isfinite(final).all()
        assert record["metadata_report"]["ok"], record["metadata_report"]
    metadata_report = job["images"][0]["metadata_report"]
    assert metadata_report["orientation"] == 1 and metadata_report["icc_preserved"]
    assert metadata_report["expected_dimensions"] == [480, 640]
    source_metadata, final_metadata = read_metadata(metadata_source, job_dir / job["images"][0]["final_output"])
    def tag_value(data: dict, name: str):
        matches = [value for key, value in data.items() if key.rsplit(":", 1)[-1].lower() == name.lower()]
        assert matches, name
        return matches[0]
    for tag in ["Make", "Model", "LensModel", "DateTimeOriginal", "ExposureTime", "FNumber", "ISO", "FocalLength", "Artist", "Copyright", "GPSLatitude", "GPSLongitude"]:
        assert tag_value(source_metadata, tag) == tag_value(final_metadata, tag), tag
    assert tag_value(final_metadata, "Orientation") == 1
    with Image.open(job_dir / job["images"][0]["final_output"]) as final_image:
        assert final_image.size == (480, 640)
    resumed_final = job_dir / job["images"][0]["final_output"]
    run_exiftool(["-all=", "-overwrite_original", str(resumed_final)])
    finalize(job_dir, resume=True)
    _, job = load_job(job_dir)
    assert job["images"][0]["metadata_report"]["ok"]
    resumed_metadata = read_metadata(resumed_final)[0]
    assert tag_value(resumed_metadata, "Make") == "Metadata Camera"
    assert tag_value(resumed_metadata, "DateTimeOriginal") == "2026:12:20 10:11:12"
    converted_rgb, _ = read_rgb(metadata_source)
    converted_outputs = [root / "格式继承.png", root / "格式继承-16bit.tif"]
    save_rgb(converted_outputs[0], converted_rgb)
    save_rgb(converted_outputs[1], converted_rgb, depth=16)
    format_reports = {}
    for converted in converted_outputs:
        report = preserve_metadata(metadata_source, converted, converted_rgb.shape[1], converted_rgb.shape[0])
        assert report["ok"], report
        assert report["orientation"] == 1 and report["icc_preserved"]
        converted_metadata = read_metadata(converted)[0]
        assert tag_value(converted_metadata, "Make") == "Metadata Camera"
        assert tag_value(converted_metadata, "GPSLatitude") == tag_value(source_metadata, "GPSLatitude")
        format_reports[converted.suffix] = report
    rgb, _ = read_rgb(job["images"][0]["source"])
    for style in [{"exposure": 0.1}, {"temperature": -0.1, "hsl": {"orange": {"hue": 1, "saturation": 2, "luminance": 3}}}, {"grain": 0.02}]:
        result = apply_grade(rgb, style)
        assert result.shape == rgb.shape and np.isfinite(result).all() and result.min() >= 0 and result.max() <= 1
    hue_probe = np.array([[[0.8, 0.1, 0.1], [0.0, 0.0, 1.0]]], dtype=np.float32)
    hue_result = apply_grade(hue_probe, {"hsl": {"red": {"hue": 0, "saturation": -3, "luminance": 0}, "orange": {"hue": 0, "saturation": -3, "luminance": 4}}})
    assert hue_result[0, 0, 0] > hue_result[0, 0, 1] and hue_result[0, 0, 0] > hue_result[0, 0, 2], "Dark red changed hue family"
    assert hue_result[0, 1, 2] > hue_result[0, 1, 0] and hue_result[0, 1, 2] > hue_result[0, 1, 1], "Blue changed hue family"
    auto_scheme = {"grade": {"exposure": 0.1}, "auto_exposure": {"target_median": 0.34, "strength": 0.8, "min": -0.35, "max": 1.1}}
    dark_grade = grade_for_record(auto_scheme, {"metrics": {"luminance": {"50": 0.15}}})
    bright_grade = grade_for_record(auto_scheme, {"metrics": {"luminance": {"50": 0.39}}})
    assert dark_grade["exposure"] > bright_grade["exposure"]
    assert dark_grade["exposure"] <= 1.2 and bright_grade["exposure"] >= -0.25
    create_cube({"contrast": 0.1}, root / "test.cube", size=5)
    assert len((root / "test.cube").read_text(encoding="utf-8").splitlines()) == 4 + 125
    print(json.dumps({"ok": True, "test_root": str(root), "job": str(job_dir), "outputs": len(outputs), "metadata_formats": list(format_reports)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(TOOL_HOME / "self-test"))
    args = parser.parse_args()
    main(Path(args.output))
