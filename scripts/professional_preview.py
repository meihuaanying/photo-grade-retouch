#!/usr/bin/env python3
"""Create non-final professional portrait comparisons from an existing photo job.

The previous job and all of its files are read-only. Outputs go to a new directory;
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
from io_utils import atomic_write_json, resolve_working_source
from photo_workflow import grade_for_record
from portrait_pro_engine import PRO_DEFAULTS, retouch_professional

VARIANTS: dict[str, dict[str, Any]] = {
    "natural": {
        "label": "A 自然专业（几何全 0）",
        "description": "几何参数全部为 0：只整理皮肤瑕疵、匀肤色、发丝、眼唇与衣物光影，不改脸型五官或身形轮廓。",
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
            "face_slim": 0.0,
            "nose_slim": 0.0,
            "body_slim": 0.0,
            "eye_enlarge": 0.0,
            "normal_relight": 0,
        },
    },
    "sculpted": {
        "label": "B 精细立体（含显式几何微调）",
        "description": "显式几何微调对照档：含非零瘦脸/鼻型/身形微调，仅在你明确同意修改轮廓时使用；正常默认流程请选自然档（几何全 0）。",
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
            "face_slim": 0.20,
            "nose_slim": 0.12,
            "body_slim": 0.10,
            "normal_relight": 0,
        },
    },
}


def _cjk_available() -> bool:
    return font(12) is not None


def font(size: int, bold: bool = False):
    candidates = [
        Path(r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
        Path("/System/Library/Fonts/PingFang.ttc"),
    ]
    for path in candidates:
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size)
            except OSError:
                continue
    return None


def _safe_text(text: str) -> str:
    if _cjk_available():
        return text
    ascii_only = "".join(ch for ch in text if ord(ch) < 128).strip(" -:()")
    return ascii_only or "preview"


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
    side = max(64.0, max(x1 - x0, y1 - y0) * 1.15)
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
    default_font = ImageFont.load_default()
    draw.text((20, 15), _safe_text(title), font=font(28, True) or default_font, fill=(238, 240, 244))
    lf = font(22) or default_font
    for idx, (im, label) in enumerate(zip(images, labels)):
        x = idx * cell_w
        txt = _safe_text(label)
        max_tw = cell_w - 32
        if draw.textlength(txt, font=lf) > max_tw:
            while len(txt) > 2 and draw.textlength(txt + "…", font=lf) > max_tw:
                txt = txt[:-1]
            txt = txt + "…"
        draw.text((x + 16, header + 8), txt, font=lf, fill=(220, 225, 232))
        canvas.paste(im, (x, header + label_h))
        if idx:
            draw.line((x, header, x, canvas.height), fill=(62, 67, 75), width=2)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, help="Existing job.json (file or directory), read-only")
    parser.add_argument("--out", required=True, help="New, separate preview directory")
    parser.add_argument("--ids", default=None, help="Comma-separated record ids; default = representative ids or first 4")
    parser.add_argument("--scheme", default=None, help="Scheme JSON id/filename in the job; default = selected_scheme_id or first schemes/*.json")
    parser.add_argument("--semantic", default="auto", choices=["auto", "mediapipe", "off"])
    parser.add_argument("--resume", action="store_true", help="Reuse only complete variant image+report pairs in this preview folder")
    parser.add_argument("--normal", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--variants", default="natural,sculpted", choices=["natural", "sculpted", "natural,sculpted", "sculpted,natural"])
    args = parser.parse_args()

    old_job_path = Path(args.job)
    if old_job_path.is_dir():
        old_job_path = old_job_path / "job.json"
    old_root = old_job_path.parent
    out = Path(args.out).resolve()
    if out.resolve() == old_root.resolve() or old_root.resolve() in out.resolve().parents:
        raise SystemExit("Use a new sibling task directory; do not write into the previous job")
    for sub in ("full", "comparisons", "reports", "schemes"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    job = json.loads(old_job_path.read_text(encoding="utf-8"))

    scheme_id = args.scheme or job.get("selected_scheme_id")
    scheme_path: Path | None = None
    if scheme_id:
        cand = old_root / "schemes" / f"{scheme_id}.json"
        if cand.is_file():
            scheme_path = cand
    if scheme_path is None:
        files = sorted((old_root / "schemes").glob("*.json")) if (old_root / "schemes").is_dir() else []
        if not files:
            raise SystemExit("No scheme JSON found in job schemes/ folder; pass --scheme with a valid scheme JSON path")
        scheme_path = files[0]
    scheme = json.loads(scheme_path.read_text(encoding="utf-8"))

    if args.ids:
        selected = {s.strip() for s in args.ids.split(",") if s.strip()}
    else:
        # Portrait preview defaults to records that actually have a verified human face
        # (from analysis/machine-analysis.json when present), not pet/object false positives.
        face_ids: set[str] = set()
        ma_path = old_root / "analysis" / "machine-analysis.json"
        if ma_path.is_file():
            try:
                ma = json.loads(ma_path.read_text(encoding="utf-8"))
                face_ids = {m["id"] for m in ma.get("images", []) if int(m.get("faces_detected") or 0) > 0}
            except Exception:
                face_ids = set()
        reps = [r["id"] for r in job["images"] if r.get("representative")]
        rep_faces = [rid for rid in reps if rid in face_ids]
        if rep_faces:
            selected = set(rep_faces[:4])
        elif face_ids:
            ordered_faces = [r["id"] for r in job["images"] if r["id"] in face_ids]
            selected = set(ordered_faces[:4])
        else:
            selected = set((reps or [r["id"] for r in job["images"]])[:4])

    variant_names = args.variants.split(",")
    overview_rows = []
    detail_rows = []
    summary: dict[str, Any] = {
        "preview_only": True,
        "source_job_read_only": str(old_job_path),
        "output": str(out),
        "scheme_used": scheme_path.stem,
        "grade": "same grade and bounded per-photo exposure as the chosen scheme",
        "records": [],
        "variants": {name: {k: v for k, v in VARIANTS[name].items() if k != "config"} for name in variant_names},
    }
    for record in job["images"]:
        if record["id"] not in selected:
            continue
        image_id = record["id"]
        cleaned = old_root / "work" / "cleaned" / f"{image_id}.tif"
        working = resolve_working_source(old_root, record)
        source = cleaned if cleaned.is_file() else working
        if not Path(source).is_file():
            source = Path(record["source"])
        base, metadata = read_rgb(source)
        old_final_rel = record.get("final_output")
        old_path = (old_root / old_final_rel) if old_final_rel else None
        has_old_final = old_path is not None and old_path.is_file()
        if has_old_final:
            old, _ = read_rgb(old_path)
            baseline_label = "旧版成片"
        else:
            old = base.copy()
            baseline_label = "原图基准（无旧成片）"
        grade = grade_for_record(scheme, record)
        full_images = [fit(old, 760, 510)]
        crops = []
        labels = [baseline_label]
        record_report: dict[str, Any] = {"id": image_id, "source_used": str(source), "baseline": str(old_path) if old_path and old_path.is_file() else str(source), "variants": {}}
        natural_box: list[float] = []
        for variant_name in variant_names:
            variant = VARIANTS[variant_name]
            config = dict(PRO_DEFAULTS)
            config.update(variant["config"])
            config["semantic"] = args.semantic
            config["normal_relight"] = 0
            variant_path = out / "full" / f"{image_id}-{variant_name}.jpg"
            report_path = out / "reports" / f"{image_id}-{variant_name}.json"
            if args.resume and variant_path.is_file() and report_path.is_file():
                result, _ = read_rgb(variant_path)
                report = json.loads(report_path.read_text(encoding="utf-8"))
            else:
                result, report = retouch_professional(base, config)
                result = apply_grade(result, grade)
                save_rgb(variant_path, result, metadata, quality=96)
                atomic_write_json(report_path, report)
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
                "identity_check": report.get("identity_check"),
                "quality_gate": report.get("quality_gate"),
                "geometry": report.get("geometry"),
                "body_geometry": report.get("body_geometry"),
            }
            del result, report
            gc.collect()
        detail_box = natural_box or (crops[0][1] if crops else [])
        overview = labelled_row(full_images, labels, f"{image_id}  整图：{('旧版成片' if has_old_final else '原图基准')} vs 专业精修", 760, 510)
        overview_path = out / "comparisons" / f"{image_id}-整图对比.jpg"
        overview.save(overview_path, quality=93, subsampling=0)
        overview_rows.append(overview)
        record_report["comparison"] = str(overview_path)
        if detail_box:
            detail_images = [face_crop(old, detail_box)] + [face_crop(read_rgb(out / "full" / f"{image_id}-{name}.jpg")[0], detail_box) for name in variant_names]
            detail = labelled_row(detail_images, labels, f"{image_id}  面部细节：统一区域对比", 640, 640)
            detail_path = out / "comparisons" / f"{image_id}-面部细节对比.jpg"
            detail.save(detail_path, quality=95, subsampling=0)
            detail_rows.append(detail)
            record_report["detail_comparison"] = str(detail_path)
        else:
            record_report["detail_comparison"] = None
            record_report["detail_skipped_reason"] = "No verified human face box; portrait detail sheet omitted"
        summary["records"].append(record_report)
        del base, old, full_images, detail_images
        gc.collect()

    found = {item["id"] for item in summary["records"]}
    missing = selected - found
    if missing:
        raise SystemExit(f"Unknown or unavailable record ids: {sorted(missing)}")
    if overview_rows:
        width = max(row.width for row in overview_rows)
        sheet = Image.new("RGB", (width, sum(row.height for row in overview_rows)), (20, 23, 28))
        y = 0
        for row in overview_rows:
            sheet.paste(row, (0, y))
            y += row.height
        sheet.save(out / "专业精修方案总览.jpg", quality=93, subsampling=0)
        if detail_rows:
            dw_sheet = max(row.width for row in detail_rows)
            detail_sheet = Image.new("RGB", (dw_sheet, sum(row.height for row in detail_rows)), (20, 23, 28))
            dy = 0
            for row in detail_rows:
                detail_sheet.paste(row, (0, dy))
                dy += row.height
            detail_sheet.save(out / "专业精修面部细节总览.jpg", quality=95, subsampling=0)
    atomic_write_json(out / "专业精修预览报告.json", summary)
    print(json.dumps({"ok": True, "records": len(summary["records"]), "overview": str(out / "专业精修方案总览.jpg"), "details": str(out / "专业精修面部细节总览.jpg")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
