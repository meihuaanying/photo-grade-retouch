#!/usr/bin/env python3
"""Open-vocabulary detection and SAM2 masks with an explicit human review gate."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from runtime_config import TOOL_HOME
os.environ.setdefault("HF_HOME", str(TOOL_HOME / "models" / "huggingface"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps


def model_source(folder: str, repo: str, override: str) -> str:
    custom = os.environ.get(override)
    if custom:
        return custom
    local = TOOL_HOME / "models" / folder
    return str(local) if (local / "model.safetensors").is_file() else repo


def load_job(path: str | Path) -> tuple[Path, dict[str, Any]]:
    job_dir = Path(path).resolve()
    return job_dir, json.loads((job_dir / "job.json").read_text(encoding="utf-8"))


def save_job(job_dir: Path, job: dict[str, Any]) -> None:
    (job_dir / "job.json").write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")


def source_path(record: dict[str, Any]) -> Path:
    return Path(record.get("working_source") or record["source"])


def font(size: int = 24) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", size)
    except OSError:
        return ImageFont.load_default()


def overlay_boxes(image: Image.Image, detections: list[dict[str, Any]], output: Path) -> None:
    im = image.convert("RGB")
    if max(im.size) > 1400:
        im.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
    sx, sy = im.width / image.width, im.height / image.height
    draw = ImageDraw.Draw(im, "RGBA")
    f = font(max(16, round(im.width / 55)))
    for index, det in enumerate(detections, 1):
        x0, y0, x1, y1 = det["bbox"]
        box = [x0 * sx, y0 * sy, x1 * sx, y1 * sy]
        color = (245, 73, 73, 255) if det.get("remove") else (52, 211, 153, 255)
        draw.rectangle(box, outline=color, width=max(2, im.width // 600))
        text = f"#{index} {det['label']} {det['score']:.2f}" + (" 删除候选" if det.get("remove") else "")
        text_box = draw.textbbox((0, 0), text, font=f)
        text_height = text_box[3] - text_box[1]
        label_y = max(0, box[1] - text_height - 10)
        draw.rectangle([box[0], label_y, min(im.width, box[0] + draw.textlength(text, font=f) + 12), box[1]], fill=(0, 0, 0, 170))
        draw.text((box[0] + 6, max(0, box[1] - text_height - 6)), text, font=f, fill=color)
    output.parent.mkdir(parents=True, exist_ok=True)
    im.save(output, quality=92)


def detect(job_dir: Path, queries: str, box_threshold: float, text_threshold: float, selected_only: bool = False) -> None:
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    job_dir, job = load_job(job_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = model_source("grounding-dino-tiny", "IDEA-Research/grounding-dino-tiny", "PHOTO_DINO_MODEL")
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()
    records = [r for r in job["images"] if not selected_only or r.get("representative")]
    all_results: dict[str, Any] = {}
    for record in records:
        path = source_path(record)
        with Image.open(path) as raw:
            original = ImageOps.exif_transpose(raw).convert("RGB")
        resized = original.copy()
        if max(resized.size) > 1536:
            resized.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
        text = queries.strip().lower()
        if not text.endswith("."):
            text += "."
        inputs = processor(images=resized, text=text, return_tensors="pt").to(device)
        with torch.inference_mode():
            outputs = model(**inputs)
        kwargs = dict(box_threshold=box_threshold, text_threshold=text_threshold, target_sizes=[resized.size[::-1]])
        try:
            results = processor.post_process_grounded_object_detection(outputs, inputs.input_ids, **kwargs)[0]
        except TypeError:
            kwargs["threshold"] = kwargs.pop("box_threshold")
            results = processor.post_process_grounded_object_detection(outputs, inputs.input_ids, **kwargs)[0]
        labels = results.get("text_labels", results.get("labels", []))
        scores = results.get("scores", [])
        boxes = results.get("boxes", [])
        sx, sy = original.width / resized.width, original.height / resized.height
        detections = []
        for det_index, (label, score, box) in enumerate(zip(labels, scores, boxes), 1):
            coords = [float(v) for v in box]
            coords = [coords[0] * sx, coords[1] * sy, coords[2] * sx, coords[3] * sy]
            area = max(0, coords[2] - coords[0]) * max(0, coords[3] - coords[1]) / (original.width * original.height)
            detections.append({"id": f"{record['id']}-D{det_index:02d}", "label": str(label), "score": round(float(score), 5), "bbox": [round(v, 2) for v in coords], "area_ratio": round(area, 6), "remove": False})
        record["detections_preview"] = str((job_dir / "detections" / f"{record['id']}.jpg").relative_to(job_dir))
        overlay_boxes(original, detections, job_dir / record["detections_preview"])
        all_results[record["id"]] = {"source": str(path), "queries": queries, "detections": detections}
        record["detection_count"] = len(detections)
        print(json.dumps({"image": record["relative_path"], "detections": len(detections)}, ensure_ascii=False), flush=True)
    (job_dir / "detections.json").write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    job["status"] = "awaiting_mask_review"
    job["masks_approved"] = False
    job["approval_token"] = None
    job["approved"] = False
    save_job(job_dir, job)


def make_masks(job_dir: Path, expand_ratio: float = 0.003) -> None:
    from transformers import Sam2Model, Sam2Processor

    job_dir, job = load_job(job_dir)
    detection_data = json.loads((job_dir / "detections.json").read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = model_source("sam2.1-hiera-base-plus", "facebook/sam2.1-hiera-base-plus", "PHOTO_SAM_MODEL")
    processor = Sam2Processor.from_pretrained(model_id)
    model = Sam2Model.from_pretrained(model_id).to(device).eval()
    for record in job["images"]:
        entry = detection_data.get(record["id"])
        if not entry:
            continue
        chosen = [d for d in entry["detections"] if d.get("remove")]
        if not chosen:
            record.pop("mask_path", None)
            record.pop("mask_preview", None)
            continue
        path = source_path(record)
        with Image.open(path) as raw:
            original = ImageOps.exif_transpose(raw).convert("RGB")
        combined = np.zeros((original.height, original.width), dtype=np.uint8)
        for det in chosen:
            box = [float(v) for v in det["bbox"]]
            inputs = processor(images=original, input_boxes=[[box]], return_tensors="pt").to(device)
            with torch.inference_mode():
                outputs = model(**inputs)
            masks = processor.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"])[0]
            scores = outputs.iou_scores.detach().cpu()
            best = int(scores[0, 0].argmax()) if scores.ndim >= 3 else int(scores.argmax())
            mask = masks[0, best].numpy() if masks.ndim == 4 else masks[best].numpy()
            combined = np.maximum(combined, (mask > 0).astype(np.uint8) * 255)
        radius = max(3, round(max(original.size) * expand_ratio))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
        combined = cv2.dilate(combined, kernel)
        mask_rel = Path("masks") / f"{record['id']}.png"
        mask_path = job_dir / mask_rel
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        success, encoded = cv2.imencode(".png", combined)
        if not success:
            raise RuntimeError(f"Cannot encode cleanup mask: {mask_path}")
        mask_path.write_bytes(encoded.tobytes())
        preview = original.copy()
        if max(preview.size) > 1400:
            preview.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
        mask_preview = cv2.resize(combined, preview.size, interpolation=cv2.INTER_NEAREST)
        base = np.asarray(preview).astype(np.float32)
        red = np.zeros_like(base)
        red[..., 0] = 255
        alpha = (mask_preview > 0)[..., None] * 0.48
        marked = np.round(base * (1 - alpha) + red * alpha).astype(np.uint8)
        marked = Image.fromarray(marked)
        draw = ImageDraw.Draw(marked)
        draw.rectangle((0, 0, marked.width, 54), fill=(0, 0, 0))
        draw.text((14, 10), f"红色为待清除区域 | {len(chosen)} 个对象", font=font(24), fill=(255, 255, 255))
        preview_rel = Path("masks") / f"{record['id']}-review.jpg"
        marked.save(job_dir / preview_rel, quality=92)
        record["mask_path"] = str(mask_rel)
        record["mask_preview"] = str(preview_rel)
        record["mask_object_count"] = len(chosen)
        print(json.dumps({"image": record["relative_path"], "mask_objects": len(chosen)}, ensure_ascii=False), flush=True)
    job["status"] = "awaiting_mask_review"
    job["masks_approved"] = False
    job["approval_token"] = None
    job["approved"] = False
    save_job(job_dir, job)


def approve_masks(job_dir: Path, confirmation: str) -> None:
    job_dir, job = load_job(job_dir)
    if job.get("status") not in {"awaiting_mask_review", "awaiting_selection"}:
        raise RuntimeError(f"Masks are not awaiting review: {job.get('status')}")
    if not confirmation.strip():
        raise ValueError("User confirmation text is required")
    job["masks_approved"] = True
    job["masks_confirmation"] = confirmation
    job["approved"] = False
    job["approval_token"] = None
    job["status"] = "awaiting_selection" if (job_dir / "proposals.json").exists() else "analyzed"
    save_job(job_dir, job)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("detect")
    p.add_argument("--job", required=True)
    p.add_argument("--queries", required=True, help="Lowercase photo-specific labels, e.g. 'person. bottle. tripod.'")
    p.add_argument("--box-threshold", type=float, default=0.32)
    p.add_argument("--text-threshold", type=float, default=0.25)
    p.add_argument("--representatives-only", action="store_true")
    p = sub.add_parser("masks")
    p.add_argument("--job", required=True)
    p.add_argument("--expand-ratio", type=float, default=0.003)
    p = sub.add_parser("approve")
    p.add_argument("--job", required=True)
    p.add_argument("--confirmation", required=True)
    args = parser.parse_args()
    if args.command == "detect":
        detect(Path(args.job), args.queries, args.box_threshold, args.text_threshold, args.representatives_only)
    elif args.command == "masks":
        make_masks(Path(args.job), args.expand_ratio)
    else:
        approve_masks(Path(args.job), args.confirmation)
    print(json.dumps({"ok": True, "job": str(Path(args.job).resolve())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
