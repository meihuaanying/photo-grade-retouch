#!/usr/bin/env python3
"""Strict workflow regression on synthetic landscape/product/architecture and a public portrait."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from color_engine import apply_grade
from design_workflow import machine_analysis, seal_analysis
from metadata_engine import run_exiftool
from photo_workflow import approve, confirm_previews_delivered, finalize, load_job, propose, scan
from region_color_engine import distinctness_report, evaluate_color_quality, small_render
from self_test import make_test_photo


def design() -> dict:
    return {
        "intent": "测试：保留主体固有色并建立轻微明暗分离",
        "reference_basis": "测试夹具：依据逐场景视觉分析，不指向真实热门案例",
        "risks": "测试：防止背景调整影响主体与肤色",
        "tone_plan": {"blacks": "保留黑位", "midtones": "轻微中间调校正", "highlights": "保护高光", "subject_background": "保持主体背景分离"},
        "color_plan": {"white_balance": "按场景校正", "key_colors": "保护关键固有色", "saturation": "保守饱和度", "harmony": "维持原图色彩关系"},
        "region_plan": {"skin_or_subject": "主体或皮肤独立保护", "clothing_or_material": "材质颜色不变", "background": "背景独立轻微调整"},
        "portrait_plan": {"skin": "保留纹理", "features": "不改变五官", "hair": "不改变发色", "body": "不改变形体", "geometry": "本测试不使用几何"},
    }


def main(root: Path, portrait: Path) -> None:
    root = root.resolve()
    if root.exists():
        raise FileExistsError(f"Use a new regression directory: {root}")
    input_dir = root / "输入"
    input_dir.mkdir(parents=True)
    for index in range(3):
        make_test_photo(input_dir / f"合成题材_{index + 1}.jpg", index)
    Image.open(portrait).convert("RGB").save(input_dir / "公开人像.jpg", quality=96)
    for source in input_dir.glob("*.jpg"):
        run_exiftool(["-overwrite_original", "-EXIF:Make=Strict Regression", "-EXIF:Model=Generalization Test", "-EXIF:Orientation#=1", str(source)])
    patch = np.zeros((8, 8, 3), np.float32)
    patch[..., 1] = 0.65
    patch[..., 2] = 0.65
    for bad in ({"temprature": 2}, {"hsl": {"aqua-blue": {"saturation": 2}}}, {"hsl": {"cyan": {"saturaton": 2}}}):
        try:
            apply_grade(patch, bad)
            raise AssertionError(f"Unsupported parameter was silently accepted: {bad}")
        except ValueError:
            pass
    aqua = apply_grade(patch, {"hsl": {"aqua": {"saturation": 10}}})
    cyan = apply_grade(patch, {"hsl": {"cyan": {"saturation": 10}}})
    assert np.array_equal(aqua, cyan), "aqua/cyan alias is not equivalent"
    saturated = np.zeros((32, 32, 3), np.float32)
    saturated[..., 0] = 0.8
    muted = np.full_like(saturated, 0.35)
    assert not evaluate_color_quality(saturated, muted)["pass"], "Colour-volume loss was not caught"
    identical = distinctness_report({"a": {"x": small_render(saturated)}, "b": {"x": small_render(saturated)}})
    assert not identical["pass"], "Identical schemes passed distinctness"
    different = distinctness_report({"a": {"x": small_render(saturated)}, "b": {"x": small_render(muted)}})
    assert different["pass"], "Clearly different schemes failed distinctness"

    job = input_dir / "豆包修图输出" / "严格流程回归"
    scan(input_dir, job, workflow_version=2)
    scheme_file = root / "scheme.json"
    scheme_file.write_text(json.dumps({"schemes": [{"id": "premature", "grade": {}, "retouch": {}}]}), encoding="utf-8")
    try:
        propose(job, scheme_file)
        raise AssertionError("Strict proposal ran before sealed analysis")
    except RuntimeError as exc:
        assert "requires machine analysis" in str(exc)
    _, job_data = load_job(job)
    ids = [r["id"] for r in job_data["images"]]
    machine = machine_analysis(job, ids)
    groups = []
    details = []
    for record in job_data["images"]:
        name = Path(record["relative_path"]).stem
        group = "portrait" if name == "公开人像" else f"scene_{record['id']}"
        groups.append({"id": group, "member_ids": [record["id"]], "visual_summary": f"测试场景 {name}", "lighting_notes": "测试光线与明暗关系记录", "color_notes": "测试白平衡和固有色记录", "preservation_priorities": ["主体", "关键颜色"]})
        machine_item = next(item for item in machine["images"] if item["id"] == record["id"])
        detail = {
            "id": record["id"], "scene_group": group,
            "visual_observations": f"已查看测试图 {name}",
            "lighting_notes": "记录测试图光线方向与高光阴影",
            "color_notes": "记录测试图色彩和饱和度",
            "confidence": "test_fixture",
            "subject_review": {"subject": "测试主体", "materials_colors": "测试材质与固有色", "background": "测试背景关系"},
        }
        if machine_item["faces_detected"]:
            detail["portrait_review"] = {"skin": "测试皮肤与纹理", "features": "测试五官保护", "hair": "测试发丝", "body_clothing": "测试形体与衣物", "geometry": "测试不使用几何"}
        details.append(detail)
    visual = {"status": "complete", "task_type": "mixed-regression", "material_summary": "公开人像与三类合成题材独立回归", "scene_groups": groups, "images": details}
    (job / "analysis" / "visual-analysis.json").write_text(json.dumps(visual, ensure_ascii=False, indent=2), encoding="utf-8")
    sealed = seal_analysis(job)
    portrait_group = next(group["id"] for group in groups if group["id"] == "portrait")
    scheme = {
        "id": "designed",
        "name": "严格流程测试",
        "analysis_digest": sealed["analysis_digest"],
        "design": design(),
        "auto_exposure": None,
        "grade": {
            "exposure": 0.03, "contrast": 2, "vibrance": 3, "skin_protection": 0.5,
            "regions": {"background": {"saturation": -2, "on_missing": "report"}},
        },
        "scene_overrides": {
            portrait_group: {
                "auto_exposure": {"mode": "subject", "target_region": "skin", "target_median": 0.45, "strength": 0.2, "min": -0.05, "max": 0.05, "fallback": "global"},
                "grade": {"regions": {"skin": {"temperature": 2, "vibrance": 2, "on_missing": "report"}}},
            }
        },
        "color_quality": {"max_highlight_clip_increase": 10.0, "max_saturation_drop_ratio": 0.5},
        "retouch": {},
    }
    scheme["design"]["scene_plans"] = {
        group["id"]: {
            "tone": f"{group['id']} 的测试影调设计",
            "color": f"{group['id']} 的测试色彩设计",
            "regions": "背景统一处理；人像组增加皮肤区域",
            "retouch": "人像仅作颜色测试，精修由独立回归覆盖" if group["id"] == portrait_group else "非人像不启用皮肤精修",
            **({"portrait_geometry": "本测试几何全部关闭"} if group["id"] == portrait_group else {}),
        }
        for group in groups
    }
    scheme_file.write_text(json.dumps({"schemes": [scheme]}, ensure_ascii=False, indent=2), encoding="utf-8")
    bad_scheme = json.loads(json.dumps(scheme))
    bad_scheme["design"]["scene_plans"].pop(next(iter(bad_scheme["design"]["scene_plans"])))
    bad_scheme_file = root / "bad-scene-plan.json"
    bad_scheme_file.write_text(json.dumps({"schemes": [bad_scheme]}, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        propose(job, bad_scheme_file)
        raise AssertionError("A scheme missing a scene-group design was accepted")
    except ValueError as exc:
        assert "scene_plans" in str(exc)
    propose(job, scheme_file)
    proposals = json.loads((job / "proposals.json").read_text(encoding="utf-8"))
    preview_reports = proposals["schemes"][0]["color_previews"]
    assert len(preview_reports) == 4
    assert all(item["report"]["quality_gate"]["pass"] for item in preview_reports)
    assert all(item["report"]["regions_applied"] >= 1 for item in preview_reports), "Background region did not execute"
    portrait_id = next(r["id"] for r in job_data["images"] if Path(r["relative_path"]).stem == "公开人像")
    portrait_report = next(item["report"] for item in preview_reports if item["id"] == portrait_id)
    assert portrait_report["subject_auto_exposure"] is not None, "Portrait subject exposure override did not execute"
    assert any(region["region"] == "skin" and region["status"] == "applied" for region in portrait_report["regions"]), "Portrait skin region did not execute"
    preview_manifest = json.loads((job / "preview-manifest.json").read_text(encoding="utf-8"))
    expected_groups = {group["id"] for group in groups}
    assert len(preview_manifest["schemes"]) == 1
    assert len(preview_manifest["schemes"][0]["items"]) == 4
    assert {item["scene_group"] for item in preview_manifest["schemes"][0]["items"]} == expected_groups
    assert all((job / item["effect_image"]).is_file() for item in preview_manifest["schemes"][0]["items"])
    try:
        approve(job, "designed", "未交付效果图时不应批准")
        raise AssertionError("Scheme approval succeeded before reference effect images were delivered")
    except RuntimeError as exc:
        assert "must be delivered" in str(exc)
    first_preview = job / preview_manifest["schemes"][0]["items"][0]["effect_image"]
    original_preview = first_preview.read_bytes()
    try:
        first_preview.write_bytes(b"broken-preview")
        try:
            confirm_previews_delivered(job, "测试：尝试交付损坏的效果图")
            raise AssertionError("A damaged reference effect image passed the preview gate")
        except RuntimeError as exc:
            assert "not readable" in str(exc)
    finally:
        first_preview.write_bytes(original_preview)
    confirm_previews_delivered(job, "自动化回归：方案总览及每个场景组的实际前后效果图已交付")
    approve(job, "designed", "自动化严格流程回归确认")
    finalize(job)
    final = json.loads((job / "final-report.json").read_text(encoding="utf-8"))
    assert final["done"] == 4 and final["errors"] == 0, final
    assert all(item["metadata"]["ok"] for item in final["items"])
    assert all(item["color_report"]["final_file_quality_gate"]["pass"] for item in final["items"])
    finalize(job, resume=True)
    resumed = json.loads((job / "final-report.json").read_text(encoding="utf-8"))
    assert resumed["done"] == 4 and resumed["errors"] == 0, "Completed job could not resume through the preview gate"
    visual_path = job / "analysis" / "visual-analysis.json"
    original = visual_path.read_text(encoding="utf-8")
    try:
        changed = json.loads(original)
        changed["material_summary"] += "，未重新封存的改动"
        visual_path.write_text(json.dumps(changed, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            finalize(job, resume=True)
            raise AssertionError("Analysis change after approval was not blocked")
        except RuntimeError as exc:
            assert "Analysis changed" in str(exc)
    finally:
        visual_path.write_text(original, encoding="utf-8")
    report = {
        "ok": True,
        "job": str(job),
        "checks": ["unknown_parameters_rejected", "aqua_cyan_equivalent", "colour_volume_gate", "scheme_distinctness", "analysis_before_design", "scene_plan_required", "scene_group_overrides", "regional_background_and_skin", "subject_exposure", "reference_effect_manifest", "preview_delivery_required", "preview_file_integrity", "approval_and_finalize", "completed_resume", "metadata", "analysis_change_lock"],
        "final_done": final["done"],
        "final_errors": final["errors"],
    }
    (root / "strict-workflow-regression.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--portrait", required=True, type=Path)
    args = parser.parse_args()
    main(args.out, args.portrait)
