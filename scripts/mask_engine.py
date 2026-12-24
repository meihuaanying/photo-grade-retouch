#!/usr/bin/env python3
"""Open-vocabulary detection and SAM2 masks with an explicit human review gate.

Models are loaded ONLY from verified local directories pinned by SHA-256 in model_manifest.py
(local_files_only=True). Missing or mismatched models fail with an actionable prepare_models.py hint.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from runtime_config import MODEL_HOME, TOOL_HOME

os.environ.setdefault("HF_HOME", str(MODEL_HOME / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from color_engine import read_rgb
from download_utils import verify_file
from io_utils import atomic_save_pil, atomic_write_json, resolve_working_source, sha256_file, sha256_json
from model_manifest import GROUNDING_DINO, SAM21

REPO_SPECS = {spec["folder"]: spec for spec in (GROUNDING_DINO, SAM21)}


def _cjk_available() -> bool:
    for p in (r"C:\Windows\Fonts\msyh.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/System/Library/Fonts/PingFang.ttc"):
        if Path(p).is_file():
            return True
    return False


def model_source(folder: str, repo: str, override: str) -> str:
    """Return a SHA-256-verified local model directory; never fall back to an unpinned remote id."""
    custom = os.environ.get(override, "").strip()
    local = Path(custom).expanduser() if custom else (MODEL_HOME / folder)
    spec = REPO_SPECS[folder]
    problems = []
    for filename, (size, sha256) in spec["files"].items():
        candidate = local / filename
        if not verify_file(candidate, size=size, sha256=sha256):
            problems.append(filename)
    if problems:
        raise RuntimeError(
            f"Model files missing or failing SHA-256 verification in {local}: {problems}. "
            f"Run: python {Path(__file__).resolve().parent / 'prepare_models.py'} --target detection "
            f"(or fix {override} to point to a verified local directory)."
        )
    return str(local)


def load_job(path: str | Path) -> tuple[Path, dict[str, Any]]:
    job_dir = Path(path).resolve()
    return job_dir, json.loads((job_dir / "job.json").read_text(encoding="utf-8"))


def save_job(job_dir: Path, job: dict[str, Any]) -> None:
    atomic_write_json(job_dir / "job.json", job)


def source_path(record: dict[str, Any], job_dir: Path | None = None) -> Path:
    if job_dir is not None:
        return resolve_working_source(job_dir, record)
    return resolve_working_source(Path.cwd(), record)


def _pil_rgb(path: Path) -> Image.Image:
    rgb, _ = read_rgb(path)
    return Image.fromarray(np.round(np.clip(rgb, 0, 1) * 255).astype(np.uint8), "RGB")


def font(size: int = 24) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (r"C:\Windows\Fonts\msyh.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", "/System/Library/Fonts/PingFang.ttc"):
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                pass
    return ImageFont.load_default()


def overlay_boxes(image: Image.Image, detections: list[dict[str, Any]], output: Path) -> None:
    im = image.convert("RGB")
    if max(im.size) > 1400:
        im.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
    sx, sy = im.width / image.width, im.height / image.height
    draw = ImageDraw.Draw(im, "RGBA")
    f = font(max(16, round(im.width / 55)))
    cjk = _cjk_available()
    for index, det in enumerate(detections, 1):
        x0, y0, x1, y1 = det["bbox"]
        box = [x0 * sx, y0 * sy, x1 * sx, y1 * sy]
        color = (245, 73, 73, 255) if det.get("remove") else (52, 211, 153, 255)
        draw.rectangle(box, outline=color, width=max(2, im.width // 600))
        tag = (" 删除候选" if cjk else " REMOVE") if det.get("remove") else ""
        text = f"#{index} {det['label']} {det['score']:.2f}" + tag
        text_box = draw.textbbox((0, 0), text, font=f)
        text_height = text_box[3] - text_box[1]
        label_y = max(0, box[1] - text_height - 10)
        draw.rectangle([box[0], label_y, min(im.width, box[0] + draw.textlength(text, font=f) + 12), box[1]], fill=(0, 0, 0, 170))
        draw.text((box[0] + 6, max(0, box[1] - text_height - 6)), text, font=f, fill=color)
    atomic_save_pil(im, output, quality=92)


def _reset_scheme_approval(job: dict[str, Any], status: str) -> None:
    job["status"] = status
    job["masks_approved"] = False
    job["approved"] = False
    job["approval_token"] = None
    job.pop("preview_delivery", None)


def detect(job_dir: Path, queries: str, box_threshold: float, text_threshold: float, selected_only: bool = False) -> None:
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    job_dir, job = load_job(job_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = model_source("grounding-dino-tiny", GROUNDING_DINO["repo"], "PHOTO_DINO_MODEL")
    processor = AutoProcessor.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id, local_files_only=True).to(device).eval()
    records = [r for r in job["images"] if not selected_only or r.get("representative")]
    all_results: dict[str, Any] = {}
    existing_detections_path = job_dir / "detections.json"
    if existing_detections_path.is_file():
        try:
            all_results = json.loads(existing_detections_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            all_results = {}
    for record in records:
        path = source_path(record, job_dir)
        original = _pil_rgb(path)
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
        record["detections_preview"] = str((job_dir / "detections" / f"{record['id']}.jpg").relative_to(job_dir).as_posix())
        overlay_boxes(original, detections, job_dir / record["detections_preview"])
        all_results[record["id"]] = {"source": str(path), "queries": queries, "detections": detections}
        record["detection_count"] = len(detections)
        print(json.dumps({"image": record["relative_path"], "detections": len(detections)}, ensure_ascii=False), flush=True)
    atomic_write_json(job_dir / "detections.json", all_results)
    job["status"] = "awaiting_mask_review"
    job["masks_approved"] = False
    job["approval_token"] = None
    job["approved"] = False
    job.pop("preview_delivery", None)
    save_job(job_dir, job)


def make_masks(job_dir: Path, expand_ratio: float = 0.003) -> None:
    import torch
    from transformers import Sam2Model, Sam2Processor

    job_dir, job = load_job(job_dir)
    detection_data = json.loads((job_dir / "detections.json").read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = model_source("sam2.1-hiera-base-plus", SAM21["repo"], "PHOTO_SAM_MODEL")
    processor = Sam2Processor.from_pretrained(model_id, local_files_only=True)
    model = Sam2Model.from_pretrained(model_id, local_files_only=True).to(device).eval()
    cjk = _cjk_available()
    for record in job["images"]:
        entry = detection_data.get(record["id"])
        chosen = [d for d in (entry or {}).get("detections", []) if d.get("remove")]
        if not chosen:
            # Clear stale masks for records that have no selected objects (including re-detected records).
            record.pop("mask_path", None)
            record.pop("mask_preview", None)
            record.pop("mask_object_count", None)
            continue
        path = source_path(record, job_dir)
        original = _pil_rgb(path)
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
            mask_u8 = (mask > 0).astype(np.uint8) * 255
            if mask_u8.shape != combined.shape:
                mask_u8 = cv2.resize(mask_u8, (combined.shape[1], combined.shape[0]), interpolation=cv2.INTER_NEAREST)
            combined = np.maximum(combined, mask_u8)
        radius = max(3, round(max(original.size) * expand_ratio))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
        combined = cv2.dilate(combined, kernel)
        mask_rel = Path("masks") / f"{record['id']}.png"
        mask_path = job_dir / mask_rel
        success, encoded = cv2.imencode(".png", combined)
        if not success:
            raise RuntimeError(f"Cannot encode cleanup mask: {mask_path}")
        from io_utils import atomic_write_bytes
        atomic_write_bytes(mask_path, encoded.tobytes())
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
        header = f"红色为待清除区域 | {len(chosen)} 个对象" if cjk else f"Red = cleanup mask | {len(chosen)} objects"
        draw.text((14, 10), header, font=font(24), fill=(255, 255, 255))
        preview_rel = Path("masks") / f"{record['id']}-review.jpg"
        atomic_save_pil(marked, job_dir / preview_rel, quality=92)
        record["mask_path"] = str(mask_rel.as_posix())
        record["mask_preview"] = str(preview_rel.as_posix())
        record["mask_object_count"] = len(chosen)
        print(json.dumps({"image": record["relative_path"], "mask_objects": len(chosen)}, ensure_ascii=False), flush=True)
    job["status"] = "awaiting_mask_review"
    job["masks_approved"] = False
    job["approval_token"] = None
    job["approved"] = False
    job.pop("preview_delivery", None)
    save_job(job_dir, job)


def mask_signature(job_dir: Path, job: dict[str, Any]) -> str:
    entries = {}
    for r in job["images"]:
        if r.get("mask_path"):
            mp = Path(str(r["mask_path"]))
            if not mp.is_absolute():
                mp = job_dir / mp
            entries[r["id"]] = sha256_file(mp.resolve())
    return sha256_json(entries)


def approve_masks(job_dir: Path, confirmation: str) -> None:
    job_dir, job = load_job(job_dir)
    if job.get("status") not in {"awaiting_mask_review", "awaiting_selection", "approved", "awaiting_proposal", "analyzed"}:
        raise RuntimeError(f"Masks are not awaiting review: {job.get('status')}")
    if not confirmation.strip():
        raise ValueError("User confirmation text is required")
    new_signature = mask_signature(job_dir, job)
    changed = new_signature != job.get("masks_signature")
    job["masks_approved"] = True
    job["masks_confirmation"] = confirmation
    job["masks_signature"] = new_signature
    strict = int(job.get("version", 1)) >= 2
    if not strict:
        job["approved"] = False
        job["approval_token"] = None
        job.pop("preview_delivery", None)
        job["status"] = "awaiting_selection" if (job_dir / "proposals.json").exists() else "analyzed"
    elif changed:
        job["approved"] = False
        job["approval_token"] = None
        job.pop("preview_delivery", None)
        job["status"] = "awaiting_proposal"
    else:
        # Same mask pixels re-confirmed: keep existing valid previews (and existing scheme approval if still valid).
        if not (job_dir / "proposals.json").is_file():
            job["status"] = "awaiting_proposal"
        elif not job.get("approved"):
            job["status"] = "awaiting_selection"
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
