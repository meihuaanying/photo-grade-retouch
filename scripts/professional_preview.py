#!/usr/bin/env python3
"""Create non-final professional portrait comparisons from an existing photo job.

The previous job and all of its files are read-only.  Outputs go to a new directory;
no approval token or final-delivery state is reused.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from color_engine import apply_grade, read_rgb, save_rgb
from photo_workflow import grade_for_record
from portrait_pro_engine import PRO_DEFAULTS, retouch_professional

VARIANTS: dict[str, dict[str, Any]] = {
    "natural": {
        "label": "A 自然专业",
        "description": "保留原皮肤与五官，减弱小瑕疵和阴影，轻度发丝、眼唇和衣物整理。",
        "config": {
            "blemish": 0.50,
            "smoothing": 0.32,
            "even_tone": 0.32,
            "brightness": 0.012,
            "texture": 0.96,
            "dodge_burn": 0.48,
            "under_eye": 0.48,
            "feature_clarity": 0.30,
            "hair_detail": 0.30,
            "hair_finish": 0.18,
            "cloth_finish": 0.18,
            "body_skin_finish": 0.22,
            "face_slim": 0.24,
            "nose_slim": 0.14,
            "body_slim": 0.12,
            "normal_relight": 0,
        },
    },
    "sculpted": {
        "label": "B 精细立体",
        "description": "在自然档基础上加强局部光影、发质和五官清晰度；几何仍为低幅度微调。",
        "config": {
            "blemish": 0.62,
            "smoothing": 0.38,
            "even_tone": 0.38,
            "brightness": 0.018,
            "texture": 0.98,
            "dodge_burn": 0.60,
            "under_eye": 0.62,
            "feature_clarity": 0.40,
            "hair_detail": 0.42,
            "hair_finish": 0.24,
            "cloth_finish": 0.24,
            "body_skin_finish": 0.28,
            "face_slim": 0.42,
            "nose_slim": 0.28,
            "body_slim": 0.18,
            "normal_relight": 0,
        },
    },
}


def font(size: int, bold: bool = False):
    candidates = [
        Path(r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
    ]
    for path in candidates:
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def fit(arr: np.ndarray, width: int, height: int) -> Image.Image:
    h, w = arr.shape[:2]
    scale = min(width / w, height / h)
    resized = cv2.resize(arr, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    canvas = np.full((height, width, 3), 0.055, np.float32)
    y, x = (height - resized.shape[0]) // 2, (width - resized.shape[1]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return Image.fromarray(np.round(np.clip(canvas, 0, 1) * 255).astype(np.uint8))


def face_crop(arr: np.ndarray, box: list[float], target: int = 640) -> Image.Image:
    h, w = arr.shape[:2]
    if not box:
        return Image.new("RGB", (target, target), (22, 24, 28))
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(x1 - x0, y1 - y0) * 1.15
    # Keep enough native pixels for a meaningful close-up; never upscale a small face.
    side = max(64.0, side)
    xa, ya = max(0, round(cx - side / 2)), max(0, round(cy - side / 2))
    xb, yb = min(w, round(cx + side / 2)), min(h, round(cy + side / 2))
    crop = arr[ya:yb, xa:xb]
    if max(crop.shape[:2]) > target:
        scale = target / max(crop.shape[:2])
        crop = cv2.resize(crop, (round(crop.shape[1] * scale), round(crop.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    return fit(crop, target, target)


def labelled_row(images: list[Image.Image], labels: list[str], title: str, cell_w: int, cell_h: int) -> Image.Image:
    header, label_h = 68, 46
    canvas = Image.new("RGB", (cell_w * len(images), header + label_h + cell_h), (20, 23, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((20, 15), title, font=font(28, True), fill=(238, 240, 244))
    for idx, (im, label) in enumerate(zip(images, labels)):
        x = idx * cell_w
        draw.text((x + 16, header + 8), label, font=font(22), fill=(220, 225, 232))
        canvas.paste(im, (x, header + label_h))
        if idx:
            draw.line((x, header, x, canvas.height), fill=(62, 67, 75), width=2)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, help="Existing completed job.json, read-only")
    parser.add_argument("--out", required=True, help="New, separate preview directory")
    parser.add_argument("--ids", default="img_0001,img_0005,img_0026")
    parser.add_argument("--semantic", default="auto", choices=["auto", "mediapipe", "off"])
    parser.add_argument("--resume", action="store_true", help="Reuse only complete variant image+report pairs in this preview folder")
    parser.add_argument("--normal", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--variants", default="natural,sculpted", choices=["natural", "sculpted", "natural,sculpted", "sculpted,natural"])
    args = parser.parse_args()
    old_job_path = Path(args.job)
    old_root = old_job_path.parent
    out = Path(args.out)
    if out.resolve() == old_root.resolve() or old_root.resolve() in out.resolve().parents:
        raise SystemExit("Use a new sibling task directory; do not write into the previous job")
    for sub in ("full", "comparisons", "reports", "schemes"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    job = json.loads(old_job_path.read_text(encoding="utf-8"))
    scheme = json.loads((old_root / "schemes" / "natural.json").read_text(encoding="utf-8"))
    selected = set(args.ids.split(","))
    variant_names = args.variants.split(",")
    overview_rows = []
    detail_rows = []
    summary: dict[str, Any] = {
        "preview_only": True,
        "source_job_read_only": str(old_job_path),
        "output": str(out),
        "grade": "same natural grade and bounded per-photo exposure as the previous job",
        "records": [],
        "variants": {name: {k: v for k, v in VARIANTS[name].items() if k != "config"} for name in variant_names},
    }
    for record in job["images"]:
        if record["id"] not in selected:
            continue
        image_id = record["id"]
        cleaned = old_root / "work" / "cleaned" / f"{image_id}.tif"
        decoded = old_root / "work" / "base" / f"{image_id}.tif"
        working = Path(record["working_source"]) if record.get("working_source") else decoded
        source = cleaned if cleaned.is_file() else (working if working.is_file() else Path(record["source"]))
        base, metadata = read_rgb(source)
        old_path = old_root / record.get("final_output", f"final/{Path(record['source']).stem}.jpg")
        old, _ = read_rgb(old_path)
        grade = grade_for_record(scheme, record)
        graded_old = old
        full_images = [fit(graded_old, 760, 510)]
        crops = []
        labels = ["旧版 方案1"]
        record_report: dict[str, Any] = {"id": image_id, "source_used": str(source), "old_final": str(old_path), "variants": {}}
        natural_box = []
        for variant_name in variant_names:
            variant = VARIANTS[variant_name]
            config = dict(PRO_DEFAULTS)
            config.update(variant["config"])
            config["semantic"] = args.semantic
            config["normal_relight"] = 0
            if variant_name == "natural":
                config["_debug_dir"] = str(out / "reports" / f"{image_id}-分区")
            variant_path = out / "full" / f"{image_id}-{variant_name}.jpg"
            report_path = out / "reports" / f"{image_id}-{variant_name}.json"
            if args.resume and variant_path.is_file() and report_path.is_file():
                result, _ = read_rgb(variant_path)
                report = json.loads(report_path.read_text(encoding="utf-8"))
            else:
                result, report = retouch_professional(base, config)
                result = apply_grade(result, grade)
                save_rgb(variant_path, result, metadata, quality=96)
                report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            full_images.append(fit(result, 760, 510))
            labels.append(variant["label"])
            box = report.get("face_boxes", [[]])[0] if report.get("face_boxes") else []
            if variant_name == "natural":
                natural_box = box
            crops.append((variant_name, box))
            record_report["variants"][variant_name] = {
                "preview": str(variant_path),
                "report": str(report_path),
                "semantic_backend": report.get("semantic_backend"),
                "normal_available": report.get("normal_available"),
                "identity_check": report.get("identity_check"),
                "quality_gate": report.get("quality_gate"),
                "elapsed_seconds": report.get("elapsed_seconds"),
                "semantic_details": report.get("semantic_details"),
                "geometry": report.get("geometry"),
                "body_geometry": report.get("body_geometry"),
                "faces": report.get("faces"),
                "warnings": report.get("semantic_warnings"),
            }
            del result, report
            gc.collect()
        # Use the new engine's box for all columns so the comparison is aligned and fair.
        detail_box = natural_box or (crops[0][1] if crops else [])
        detail_images = [face_crop(graded_old, detail_box)] + [face_crop(read_rgb(out / "full" / f"{image_id}-{name}.jpg")[0], detail_box) for name in variant_names]
        overview = labelled_row(full_images, labels, f"{image_id}  整图：旧版 vs 专业精修", 760, 510)
        detail = labelled_row(detail_images, labels, f"{image_id}  面部细节：统一区域对比", 640, 640)
        overview_path = out / "comparisons" / f"{image_id}-整图对比.jpg"
        detail_path = out / "comparisons" / f"{image_id}-面部细节对比.jpg"
        overview.save(overview_path, quality=93, subsampling=0)
        detail.save(detail_path, quality=95, subsampling=0)
        overview_rows.append(overview)
        detail_rows.append(detail)
        record_report["comparison"] = str(overview_path)
        record_report["detail_comparison"] = str(detail_path)
        summary["records"].append(record_report)
        del base, old, graded_old, full_images, detail_images
        gc.collect()
    found = {item["id"] for item in summary["records"]}
    missing = selected - found
    if missing:
        raise SystemExit(f"Unknown or unavailable record ids: {sorted(missing)}")
    if overview_rows:
        width = max(row.width for row in overview_rows)
        sheet = Image.new("RGB", (width, sum(row.height for row in overview_rows)), (20, 23, 28))
        detail_sheet = Image.new("RGB", (width, sum(row.height for row in detail_rows)), (20, 23, 28))
        y = 0
        for row, detail in zip(overview_rows, detail_rows):
            sheet.paste(row, (0, y))
            detail_sheet.paste(detail, (0, y))
            y += row.height
        sheet.save(out / "专业精修方案总览.jpg", quality=93, subsampling=0)
        detail_sheet.save(out / "专业精修面部细节总览.jpg", quality=95, subsampling=0)
    (out / "专业精修预览报告.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "records": len(summary["records"]), "overview": str(out / "专业精修方案总览.jpg"), "details": str(out / "专业精修面部细节总览.jpg")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
