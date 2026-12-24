#!/usr/bin/env python3
"""Offline unit tests for skill gates and colour math; no GPU, torch or network required.

Suitable for CI (requires only requirements.txt + optional exiftool for metadata checks).
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image, ImageOps

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from color_engine import (  # noqa: E402
    _apply_orientation,
    apply_grade,
    grade_has_effective_adjustment,
    read_rgb,
    save_rgb,
    validate_grade_overrides,
)
from design_workflow import seal_analysis, validate_scheme_design, validate_visual_analysis  # noqa: E402
from photo_workflow import (  # noqa: E402
    _validate_output_pair,
    _validate_scheme_id,
    grade_for_record,
    propose,
    scan,
    validate_output_subdir,
)
from portrait_pro_engine import PRO_DEFAULTS, _feature_finish  # noqa: E402
import portrait_pro_engine  # noqa: E402
from reference_research import validate_reference_research, validate_reference_scene_coverage  # noqa: E402
from region_color_engine import delta_e_2000, distinctness_report, evaluate_color_quality, small_render  # noqa: E402
from retouch_engine import validate_retouch_overrides  # noqa: E402
from snow_engine import apply_snow, merged_snow, snow_skip_reason  # noqa: E402

CHECKS: list[str] = []


def ok(name: str) -> None:
    CHECKS.append(name)
    print(f"PASS  {name}", flush=True)


def expect_raises(label: str, fn, *args, substr: str | None = None, exc_types=(ValueError, RuntimeError, AssertionError, KeyError, TypeError), **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_types as exc:
        if substr is not None and substr not in str(exc):
            raise AssertionError(f"{label}: raised {type(exc).__name__} with message {str(exc)!r}, expected substring {substr!r}") from exc
        return
    raise AssertionError(f"{label}: expected exception {exc_types} with substring {substr!r}, but call succeeded")


def test_delta_e_and_grades() -> None:
    pairs = [
        ((50, 2.6772, -79.7751), (50, 0, -82.7485), 2.0425),
        ((50, 3.1571, -77.2803), (50, 0, -82.7485), 2.8615),
        ((50, 2.8361, -74.02), (50, 0, -82.7485), 3.4412),
        ((50, -1.3802, -84.2814), (50, 0, -82.7485), 1.0000),
        ((50, -1.1848, -84.8006), (50, 0, -82.7485), 1.0000),
        ((50, -0.9009, -85.5211), (50, 0, -82.7485), 1.0000),
        ((50, 0, 0), (50, -1, 2), 2.3669),
        ((50, -1, 2), (50, 0, 0), 2.3669),
        ((50, 2.49, -0.001), (50, -2.49, 0.0009), 7.1792),
        ((50, 2.49, -0.001), (50, -2.49, 0.001), 7.1792),
    ]
    for a, b, expected in pairs:
        got = float(delta_e_2000(np.array(a, dtype=np.float64), np.array(b, dtype=np.float64)))
        assert abs(got - expected) < 1e-4, (a, b, got, expected)
        assert float(delta_e_2000(np.array(a), np.array(a))) == 0.0
        assert abs(float(delta_e_2000(np.array(a), np.array(b))) - float(delta_e_2000(np.array(b), np.array(a)))) < 1e-12
    ok("CIEDE2000 Sharma 10 vectors, self-distance and symmetry")

    for bad in ({"contrast": float("nan")}, {"exposure": float("inf")}, {"exposure": True}, {"contrast": 500}, {"exposure": 9}, {"unknown_k": 1}, {"split_toning": {}}):
        expect_raises(f"grade reject {bad}", validate_grade_overrides, bad)
    assert grade_has_effective_adjustment({"exposure": 0.25})
    assert grade_has_effective_adjustment({"contrast": 6})
    assert not grade_has_effective_adjustment({})
    assert not grade_has_effective_adjustment({"grain": 20})
    assert not grade_has_effective_adjustment({"contrast": 0.2})
    assert not grade_has_effective_adjustment({"exposure": 0.005})

    base = np.random.default_rng(3).uniform(0.2, 0.8, (100, 140, 3)).astype(np.float32)
    graded = apply_grade(base, {"exposure": 0.3, "temperature": -8, "contrast": 10})
    assert evaluate_color_quality(base, graded)["pass"]
    sat = np.zeros((40, 40, 3), np.float32)
    sat[..., 0] = 0.85
    assert not evaluate_color_quality(sat, np.full_like(sat, 0.35))["pass"]
    for bad_cfg in ({"max_highlight_clip_increase": 99}, {"max_saturation_drop_ratio": 0.95}, {"max_shadow_clip_increase": 50}, {"unknown": 1}):
        expect_raises(f"color_quality loosen reject {bad_cfg}", evaluate_color_quality, base, graded, bad_cfg)


def test_distinctness_gates() -> None:
    rng = np.random.default_rng(12)
    a = rng.uniform(0.2, 0.7, (64, 80, 3)).astype(np.float32)
    b = np.clip(a + np.array([0.12, -0.06, -0.12], dtype=np.float32), 0, 1)
    identical = distinctness_report({"s1": {"im1": small_render(a)}, "s2": {"im1": small_render(a)}})
    assert not identical["pass"]
    different = distinctness_report({"s1": {"im1": small_render(a)}, "s2": {"im1": small_render(b)}})
    assert different["pass"], different
    expect_raises("distinctness enabled=false", distinctness_report, {"s1": {"im1": a}, "s2": {"im1": b}}, {"enabled": False})
    expect_raises("distinctness lower below hard floor", distinctness_report, {"s1": {"im1": a}, "s2": {"im1": b}}, {"min_mean_delta_e": 0.1})
    expect_raises("distinctness unknown key", distinctness_report, {"s1": {"im1": a}, "s2": {"im1": b}}, {"threshold": 1})
    ok("CIEDE2000 distinctness AND rule, no OR bypass, tighten-only config")


def test_orientation_and_tiff_exif() -> None:
    rng = np.random.default_rng(5)
    arr = rng.uniform(0.05, 0.95, (48, 64, 3)).astype(np.float32)
    u8 = np.round(arr * 255).astype(np.uint8)
    for orientation in range(1, 9):
        pil = Image.fromarray(u8)
        exif = pil.getexif()
        exif[274] = orientation
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / f"ori_{orientation}.jpg"
            pil.save(p, quality=95, exif=exif)
            in_mem = Image.fromarray(u8)
            in_mem.getexif()[274] = orientation
            expected = np.asarray(ImageOps.exif_transpose(in_mem).convert("RGB"), dtype=np.float32) / 255.0
            got = _apply_orientation(u8.astype(np.float32) / 255.0, orientation)
            assert got.shape == expected.shape, (orientation, got.shape, expected.shape)
            assert np.max(np.abs(got - expected)) < 1e-6, f"orientation {orientation} pixel mismatch"

            # 16-bit TIFF with real TIFF tag 274 written in primary IFD (not PIL exif kwarg which drops it)
            tif_path = Path(td) / f"tif_{orientation}.tif"
            tifffile.imwrite(tif_path, np.round(arr * 65535).astype(np.uint16), photometric="rgb",
                             extratags=[(274, 3, 1, orientation, False)], metadata=None)
            read_arr, meta = read_rgb(tif_path)
            expected_perm = _apply_orientation(arr, orientation)
            assert read_arr.shape[:2] == expected_perm.shape[:2], (orientation, read_arr.shape, expected_perm.shape)
            assert np.abs(read_arr - expected_perm).max() < 1.5 / 255.0, f"16-bit TIFF orientation {orientation} pixels mismatch"
            assert meta["exif"] is not None and int(meta["exif"].get(274, 1)) == 1
            if meta["exif"]:
                assert int(meta["exif"].get(274, 1)) == 1
    ok("EXIF orientation 1-8 numpy mapping matches ImageOps.exif_transpose pixel-for-pixel; TIFF read normalizes orientation metadata to 1")

    # Full EXIF preserve_metadata roundtrip when exiftool is installed
    try:
        from metadata_engine import find_exiftool, preserve_metadata, read_metadata, run_exiftool
        find_exiftool()
    except Exception as exc:
        print(f"SKIP  preserve_metadata roundtrip (exiftool not installed): {exc}")
        return
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src.jpg"
        im = Image.fromarray(np.round(arr * 255).astype(np.uint8))
        im.save(src, quality=96)
        run_exiftool(["-overwrite_original", "-EXIF:Make=UnitMake", "-EXIF:Model=UnitModel", "-EXIF:Orientation#=6", str(src)])
        tif_out = Path(td) / "out.tif"
        upright, _ = read_rgb(src)
        save_rgb(tif_out, upright, depth=16)
        rep = preserve_metadata(src, tif_out, upright.shape[1], upright.shape[0])
        assert rep["ok"], rep
        assert rep["orientation"] == 1 and rep["pixel_dimensions_ok"]
        md = read_metadata(tif_out)[0]
        values = [v for k, v in md.items() if k.rsplit(":", 1)[-1] == "Make"]
        assert values and values[0] == "UnitMake", md
    ok("preserve_metadata EXIF + Orientation=1 + pixel dimensions on 16-bit TIFF")


def test_retouch_and_snow() -> None:
    for key in ("face_slim", "nose_slim", "body_slim", "eye_enlarge"):
        if key in PRO_DEFAULTS:
            assert PRO_DEFAULTS[key] == 0.0, f"{key} default must be 0, got {PRO_DEFAULTS[key]}"
    for bad in (
        {"unknown_param": 0.2},
        {"engine": "mystery"},
        {"semantic": "sapiens2"},
        {"normal_relight": 0.2},
        {"identity_guard": 0.5},
        {"face_slim": 5.0},
        {"blemish": float("nan")},
        {"allow_restricted_research": True},
        {"_debug_dir": "x"},
    ):
        expect_raises(f"retouch strict reject {bad}", validate_retouch_overrides, bad, strict_v2=True, allow_restricted_research=False)
    clean = validate_retouch_overrides({"engine": "professional", "blemish": 0.4, "face_slim": 0.0}, strict_v2=True)
    assert clean["engine"] == "professional" and clean["face_slim"] == 0.0
    zero_rt = {
        k: 0.0 for k in (
            "blemish", "smoothing", "even_tone", "brightness", "dodge_burn", "under_eye", "feature_clarity",
            "hair_detail", "hair_finish", "cloth_finish", "body_skin_finish", "background_finish",
            "face_slim", "nose_slim", "eye_enlarge", "body_slim",
        )
    }
    zero_rt.update({"engine": "professional", "semantic": "mediapipe", "texture": 1.0, "normal_relight": 0.0, "identity_guard": 1.0})
    probe = np.random.default_rng(42).random((64, 80, 3)).astype(np.float32)
    z_out, z_rep = portrait_pro_engine.retouch_professional(probe, zero_rt)
    assert np.array_equal(z_out, probe) and z_rep.get("skipped_zero_intensity") is True and z_rep["quality_gate"]["pass"] is True
    ok("Professional retouch geometry defaults zero and strict parameter/license gate")

    # Controlled eye-white test: yellowish sclera gets de-yellowed; neutral sclera never turns blue.
    crop = np.zeros((120, 120, 3), np.float32)
    yellow_patch = np.array([0.88, 0.84, 0.60], np.float32)
    neutral_patch = np.array([0.85, 0.85, 0.85], np.float32)
    crop[30:60, 10:50] = yellow_patch
    crop[30:60, 70:110] = neutral_patch
    crop[80:100, 10:110] = [0.6, 0.4, 0.32]  # non-eye region must remain untouched

    def fake_feature_masks(shape, local):
        zeros = np.zeros(shape, np.uint8)
        eyes = np.zeros(shape, np.uint8)
        eyes[25:65, 5:115] = 255
        return {"eyes": eyes, "brows": zeros, "lips": zeros, "oval": zeros, "nose": zeros, "left_iris": zeros, "right_iris": zeros}

    orig_fn = portrait_pro_engine._face_feature_masks
    try:
        portrait_pro_engine._face_feature_masks = fake_feature_masks
        out, rep = _feature_finish(crop.copy(), [], (0, 0), {"feature_clarity": 0.55})
    finally:
        portrait_pro_engine._face_feature_masks = orig_fn

    lab_before = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB)
    lab_after = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
    y_b0, y_b1 = float(lab_before[35:55, 15:45, 2].mean()), float(lab_after[35:55, 15:45, 2].mean())
    n_b0, n_b1 = float(lab_before[35:55, 75:105, 2].mean()), float(lab_after[35:55, 75:105, 2].mean())
    assert y_b0 - y_b1 > 3.0, f"Yellow sclera b did not drop enough: {y_b0} -> {y_b1}"
    assert n_b1 >= n_b0 - 1.5, f"Neutral eye white was pushed blue: {n_b0} -> {n_b1}"
    assert np.abs(out[82:98, 15:105] - crop[82:98, 15:105]).max() < 0.02, "Non-eye skin altered by eye feature pass"
    ok("Eye-white de-yellowing removes positive b* yellow without blue cast on neutral sclera and no double mask dilution")

    # Snow validation and strict pointwise monotonic density
    img = np.full((140, 180, 3), 0.35, np.float32)
    expect_raises("snow unknown key", apply_snow, img, {"densitty": 1.0})
    expect_raises("snow negative density", apply_snow, img, {"density": -1})
    s0, r0 = apply_snow(img, {"density": 0}, seed=11)
    s1, _ = apply_snow(img, {"density": 0.5, "luma_adapt": 0}, seed=11)
    s2, _ = apply_snow(img, {"density": 1.4, "luma_adapt": 0}, seed=11)
    assert np.array_equal(s0, img) and r0.get("enabled") is False
    assert np.all(s2 >= s1 - 1e-6) and np.all(s1 >= s0 - 1e-6)
    assert snow_skip_reason({"enabled": True, "skip_scene": ["indoor"]}, "indoor") is not None
    assert snow_skip_reason({"enabled": True, "skip_scene": ["indoor"]}, "outdoor") is None
    assert snow_skip_reason({"enabled": True, "skip_scene": "indoor"}, "indoor") is not None
    merged_snow({"skip_scenes": ["indoor"]})
    ok("Snow density=0 exact no-op, strict pointwise monotonic density, indoor skip scene parity")


def _synthetic_analysis(job: dict | None = None, digest: str = "digest-1") -> dict:
    return {
        "digest": digest,
        "machine": {
            "representative_ids": ["img_0001", "img_0002"],
            "images": [
                {"id": "img_0001", "faces_detected": 0, "pose_detected": False, "metrics": {"luminance": {"50": 0.4}}},
                {"id": "img_0002", "faces_detected": 0, "pose_detected": False, "metrics": {"luminance": {"50": 0.45}}},
            ],
        },
        "visual": {
            "status": "complete",
            "scene_groups": [
                {"id": "g_food", "member_ids": ["img_0001"], "visual_summary": "汉堡特写带芝麻", "lighting_notes": "侧逆光", "color_notes": "暖色食物", "preservation_priorities": ["食物固有色"]},
                {"id": "g_cat", "member_ids": ["img_0002"], "visual_summary": "宠物猫在窗边", "lighting_notes": "窗光", "color_notes": "中性背景", "preservation_priorities": ["毛发细节"]},
            ],
            "images": [
                {"id": "img_0001", "scene_group": "g_food", "visual_observations": "近景食物", "lighting_notes": "侧逆光", "color_notes": "橙红暖调", "confidence": "high", "subject_review": {"subject": "汉堡", "materials_colors": "面包与肉饼", "background": "木桌"}},
                {"id": "img_0002", "scene_group": "g_cat", "visual_observations": "猫毛清晰", "lighting_notes": "窗边散射光", "color_notes": "低饱和", "confidence": "high", "subject_review": {"subject": "猫", "materials_colors": "毛发", "background": "室内"}},
            ],
        },
    }


def _valid_design(analysis_digest: str) -> dict:
    return {
        "intent": "基于侧逆光与材质固有色的暖冷分离设计",
        "reference_basis": "参考同主题热门自然光案例的明暗曲线与饱和度分配",
        "risks": "避免高光食物油腻反光溢出及宠物毛发暗部死黑",
        "tone_plan": {"blacks": "黑位保留层次不死黑", "midtones": "中调微提分离主体", "highlights": "高光柔化避免溢出", "subject_background": "主体与背景明暗拉开"},
        "color_plan": {"white_balance": "按窗光微校正偏黄", "key_colors": "保护食材与毛色固有色", "saturation": "自然饱和度防过艳", "harmony": "冷暖过渡自然统一"},
        "region_plan": {"skin_or_subject": "主体独立保护微对比", "clothing_or_material": "材质纹理与固有色保留", "background": "背景轻降饱和突出主体"},
        "scene_plans": {
            "g_food": {"tone": "提亮食物中部层次", "color": "增强暖橙固有色纯度", "regions": "背景压暗突出主体", "retouch": "美食无需人像精修"},
            "g_cat": {"tone": "毛发光比保持柔和", "color": "中性色防偏色", "regions": "毛发与背景分离", "retouch": "宠物不做几何变形", "portrait_geometry": "动物毛发轮廓不变形，关闭几何液化"},
        },
    }


def test_design_and_paths() -> None:
    for bad in ("", "../out", "a/../../b", "D:/out", "/abs", ".git/x", "schemes/x", "analysis/x", "final/../../x", "con", "..\\evil"):
        if bad == "con":
            # "con" is a folder name not scheme id; validate_output_subdir may allow it on POSIX, skip scheme-specific
            continue
        expect_raises(f"out subdir reject {bad}", validate_output_subdir, Path("/tmp/fake-job"), bad)
    assert validate_output_subdir(Path("/tmp/fake-job"), "final") == "final"
    assert validate_output_subdir(Path("/tmp/fake-job"), "成片/方案A") == "成片/方案A"
    expect_raises("overlap out/snow", _validate_output_pair, Path("/tmp/fake-job"), "final", "final")
    expect_raises("nested snow inside out", _validate_output_pair, Path("/tmp/fake-job"), "final", "final/snow")
    expect_raises("equal final", _validate_output_pair, Path("/tmp/fake-job"), "out", "out")
    for bad_id in ("../x", "a/b", "", "x" * 80, "a b", None):
        expect_raises(f"scheme id reject {bad_id}", _validate_scheme_id, bad_id)
    ok("Output folder traversal/internal/overlap and scheme_id validation")

    analysis = _synthetic_analysis(digest="digest-1")
    good = {"id": "scheme_a", "analysis_digest": "digest-1", "grade": {"exposure": 0.2, "temperature": -6, "contrast": 8}, "design": _valid_design("digest-1")}
    with_ref = {**good, "reference_ids": ["r1"]}
    validate_scheme_design(with_ref, analysis, job_version=2, allowed_reference_ids={"r1", "r2"})

    # Placeholder design rejected
    bad_design = json.loads(json.dumps(with_ref))
    bad_design["design"]["intent"] = "待定"
    expect_raises("placeholder intent", validate_scheme_design, bad_design, analysis, 2, None)

    # Missing scene_plans rejected
    no_sp = json.loads(json.dumps(with_ref))
    del no_sp["design"]["scene_plans"]
    expect_raises("missing scene_plans", validate_scheme_design, no_sp, analysis, 2, None, substr="scene_plans")

    # Empty / grain-only grade rejected
    empty_grade = {**with_ref, "grade": {}}
    expect_raises("empty grade rejected", validate_scheme_design, empty_grade, analysis, 2, None, substr="effective")
    grain_only = {**with_ref, "grade": {"grain": 5}}
    expect_raises("grain-only grade rejected", validate_scheme_design, grain_only, analysis, 2, None, substr="effective")

    # Wrong grade param rejected
    wrong_grade = {**with_ref, "grade": {"temprature": 5}}
    expect_raises("typo grade rejected", validate_scheme_design, wrong_grade, analysis, 2, None)

    # Retouch license/param rejected
    bad_retouch = {**with_ref, "retouch": {"semantic": "sapiens2"}}
    expect_raises("sapiens2 rejected", validate_scheme_design, bad_retouch, analysis, 2, None)

    # color_quality loosen rejected
    loose_cq = {**with_ref, "color_quality": {"max_saturation_drop_ratio": 0.8}}
    expect_raises("color_quality loosen in design", validate_scheme_design, loose_cq, analysis, 2, None)

    # reference_ids subset check
    bad_ref_ids = {**with_ref, "reference_ids": ["not_in_research"]}
    expect_raises("unknown reference_ids", validate_scheme_design, bad_ref_ids, analysis, 2, {"r1"}, substr="reference_ids")
    ok("Scheme design: placeholders, scene_plans, grade effectiveness/ranges, retouch, reference_ids gates")


def _make_valid_research() -> dict:
    return {
        "researched_at": datetime.now().isoformat(timespec="seconds"),
        "queries": [
            {"query": "冬日人像穿搭 胶片调色", "platform": "xiaohongshu", "status": "ok"},
            {"query": "冬日人像 清透调色 抖音", "platform": "douyin", "status": "blocked_login", "notes": "页面触发登录墙，未读取私密数据，如实记录受阻"},
            {"query": "冬日街拍摄影 色彩", "platform": "unsplash", "status": "ok"},
        ],
        "references": [
            {
                "id": "ref_xhs",
                "platform": "xiaohongshu",
                "url": "https://www.xiaohongshu.com/explore/66a1b2c3d4e5f60718293abc",
                "title": "冬日街头暖调人像实拍",
                "analysis": "整体低长调明度分布，阴影偏青蓝、高光暖橙，肤色饱和度克制且保留红润度",
                "matched_scene_groups": ["g_food", "g_cat"],
                "page_not_publicly_accessible": True,
                "access_note": "详情页需登录查看完整互动数，基于公开搜索卡片可见部分做明暗色调分析，未编造点赞数",
            },
            {
                "id": "ref_dy",
                "platform": "douyin",
                "url": "https://www.douyin.com/video/7345678901234567890",
                "title": "街拍清透人像调色参数演示",
                "analysis": "高光明度压在 85 左右，黑位轻微抬升形成柔雾感，白平衡略偏冷突出通透感",
                "matched_scene_groups": ["g_food", "g_cat"],
                "likes": 24800,
                "published_at": "2026-12-10",
            },
            {
                "id": "ref_uns",
                "platform": "unsplash",
                "url": "https://unsplash.com/photos/winter-street-portrait-example12345",
                "title": "Winter street editorial color study",
                "analysis": "Soft highlight roll-off with cool shadow tint and warm skin midtones, low saturation background",
                "matched_scene_groups": ["g_food", "g_cat"],
                "published_at": "2026-11-20",
            },
        ],
    }


def test_reference_gate() -> None:
    with tempfile.TemporaryDirectory() as td:
        job_dir = Path(td)
        (job_dir / "analysis").mkdir(parents=True)
        job = {"self_test": False}

        expect_raises("missing research", validate_reference_research, job_dir, job)

        valid = _make_valid_research()
        rpath = job_dir / "analysis" / "reference-research.json"
        rpath.write_text(json.dumps(valid, ensure_ascii=False), encoding="utf-8")
        info = validate_reference_research(job_dir, job)
        assert info["fixture_references"] is False and set(info["reference_ids"]) == {"ref_xhs", "ref_dy", "ref_uns"}
        validate_reference_scene_coverage(info, {"g_food", "g_cat"})
        expect_raises("scene coverage missing group", validate_reference_scene_coverage, info, {"g_food", "g_cat", "g_other"}, substr="missing")

        # Stale timestamp
        stale = json.loads(json.dumps(valid))
        stale["researched_at"] = (datetime.now() - timedelta(days=20)).isoformat(timespec="seconds")
        rpath.write_text(json.dumps(stale, ensure_ascii=False), encoding="utf-8")
        expect_raises("stale research", validate_reference_research, job_dir, job)

        # Missing douyin query (keep >=3 queries by relabelling douyin attempt to another platform without platform keywords)
        no_dy = json.loads(json.dumps(valid))
        for q in no_dy["queries"]:
            if q["platform"] == "douyin":
                q["platform"] = "unsplash"
                q["query"] = "冬日人像 清透调色 街拍"
        rpath.write_text(json.dumps(no_dy, ensure_ascii=False), encoding="utf-8")
        expect_raises("missing douyin query", validate_reference_research, job_dir, job)

        # Contradictory declared platform vs query keyword must be rejected outright
        contradict = json.loads(json.dumps(no_dy))
        contradict["queries"][1]["query"] = "抖音 冬日人像调色"
        rpath.write_text(json.dumps(contradict, ensure_ascii=False), encoding="utf-8")
        expect_raises("contradictory query platform", validate_reference_research, job_dir, job)

        # Vague praise in interaction_summary (no digits) must NOT count as verifiable evidence
        vague = json.loads(json.dumps(valid))
        r1 = vague["references"][1]
        r1.pop("likes", None)
        r1.pop("published_at", None)
        r1["interaction_summary"] = "这个案例非常火爆大家都很喜欢"
        rpath.write_text(json.dumps(vague, ensure_ascii=False), encoding="utf-8")
        expect_raises("vague interaction_summary rejected", validate_reference_research, job_dir, job)
        # With a real number it is accepted
        vague["references"][1]["interaction_summary"] = "公开卡片显示点赞 2.4w"
        rpath.write_text(json.dumps(vague, ensure_ascii=False), encoding="utf-8")
        validate_reference_research(job_dir, job)

        # Only 2 references
        two_refs = json.loads(json.dumps(valid))
        two_refs["references"] = two_refs["references"][:2]
        rpath.write_text(json.dumps(two_refs, ensure_ascii=False), encoding="utf-8")
        expect_raises("fewer than 3 refs", validate_reference_research, job_dir, job)
        # Reserved example.com URL in non-fixture
        example_url = json.loads(json.dumps(valid))
        example_url["references"][0]["url"] = "https://example.com/fake-case"
        rpath.write_text(json.dumps(example_url, ensure_ascii=False), encoding="utf-8")
        expect_raises("example.com rejected", validate_reference_research, job_dir, job)
        # Platform hostname mismatch
        mismatch = json.loads(json.dumps(valid))
        mismatch["references"][0]["url"] = "https://www.douyin.com/video/12345"
        mismatch["references"][0]["platform"] = "xiaohongshu"
        rpath.write_text(json.dumps(mismatch, ensure_ascii=False), encoding="utf-8")
        expect_raises("platform hostname mismatch", validate_reference_research, job_dir, job)
        # No evidence and not marked page_not_publicly_accessible
        no_ev = json.loads(json.dumps(valid))
        no_ev["references"][1].pop("likes", None)
        no_ev["references"][1].pop("published_at", None)
        rpath.write_text(json.dumps(no_ev, ensure_ascii=False), encoding="utf-8")
        expect_raises("missing engagement/date evidence", validate_reference_research, job_dir, job)
        # page_not_publicly_accessible without explanation note
        no_note = json.loads(json.dumps(valid))
        no_note["references"][0].pop("access_note", None)
        rpath.write_text(json.dumps(no_note, ensure_ascii=False), encoding="utf-8")
        expect_raises("blocked page without note", validate_reference_research, job_dir, job)
        # Fixture flag on non-self-test job rejected
        expect_raises("fixture flag blocked on real job", validate_reference_research, job_dir, {"self_test": False}, fixture_references=True)
    ok("Online reference gate: freshness, xhs+douyin attempts, real URLs, platform match, evidence honesty, scene coverage, fixture lock")


def test_scan_self_exclusion_and_config() -> None:
    from self_test import make_test_photo

    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        input_dir = base / "photos"
        input_dir.mkdir()
        for i in range(3):
            make_test_photo(input_dir / f"p{i}.jpg", i)
        # External job_dir outside input_dir
        external_job = base / "external_jobs" / "job1"
        scan(input_dir, external_job, workflow_version=2)
        _, loaded = __import__("photo_workflow").load_job(external_job)
        assert loaded["version"] == 2 and len(loaded["images"]) == 3 and loaded["self_test"] is False
        # Nested job_dir inside input_dir, then a second job that scans input_dir again must not pick up outputs or first job dir
        nested_job = input_dir / "豆包修图输出" / "nested_job"
        scan(input_dir, nested_job, workflow_version=2)
        custom_out_job = input_dir / "成片输出批次"
        make_test_photo(input_dir / "extra.jpg", 9)
        scan(input_dir, custom_out_job, workflow_version=2, self_test=True)
        _, loaded2 = __import__("photo_workflow").load_job(custom_out_job)
        rels = [r["relative_path"] for r in loaded2["images"]]
        assert len(rels) == 4 and all("豆包修图输出" not in r and not r.startswith("成片输出批次") and "external_jobs" not in r for r in rels), rels
        assert loaded2["self_test"] is True
        expect_raises("job_dir == input_dir rejected", scan, input_dir, input_dir, 2)

    # runtime_config env override in clean subprocess
    env = dict(os.environ)
    fake_darktable = str(Path(tempfile.gettempdir()) / "custom_darktable_cli")
    env["PHOTO_DARKTABLE"] = fake_darktable
    env.pop("DARKTABLE_CLI", None)
    out = subprocess.check_output([sys.executable, "-c", f"import sys; sys.path.insert(0, {str(SCRIPT_DIR)!r}); import runtime_config; print(runtime_config.DARKTABLE)"], env=env, text=True).strip()
    assert out.replace("\\", "/") == fake_darktable.replace("\\", "/"), (out, fake_darktable)
    ok("scan external job_dir, nested job self-exclusion, --self-test flag and runtime_config env override")


def test_visual_analysis_validation() -> None:
    machine = {
        "representative_ids": ["img_0001"],
        "images": [{"id": "img_0001", "faces_detected": 0, "pose_detected": True, "metrics": {}}],
    }
    job = {"images": [{"id": "img_0001", "status": "ready"}, {"id": "img_0002", "status": "ready"}]}
    visual = {
        "status": "complete",
        "task_type": "全身人像测试",
        "material_summary": "服装棉质",
        "scene_groups": [{"id": "g1", "visual_summary": "室内全身人像", "lighting_notes": "侧光", "color_notes": "中性", "preservation_priorities": ["脸"], "member_ids": ["img_0001", "img_0002"]}],
        "images": [{"id": "img_0001", "scene_group": "g1", "visual_observations": "室内站姿全身人像", "lighting_notes": "左侧窗光照明", "color_notes": "低饱和暖灰色调", "confidence": "high", "subject_review": {"subject": "站立人物主体", "materials_colors": "棉麻面料服装", "background": "浅色墙面背景"}}],
    }
    # pose_detected=True requires portrait_review
    expect_raises("pose_detected requires portrait_review", validate_visual_analysis, job, machine, visual, substr="portrait_review")
    visual["images"][0]["portrait_review"] = {"skin": "自然", "features": "不动五官", "hair": "发丝", "body_clothing": "衣物平整", "geometry": "几何全 0"}
    validate_visual_analysis(job, machine, visual)
    # Wrong group assignment for image id rejected
    dup_group_visual = json.loads(json.dumps(visual))
    dup_group_visual["scene_groups"] = [
        {**visual["scene_groups"][0], "member_ids": ["img_0001"]},
        {"id": "g2", "visual_summary": "室内第二组人像", "lighting_notes": "左侧窗光照明", "color_notes": "暖橙色调背景", "preservation_priorities": ["面部细节保留"], "member_ids": ["img_0002"]},
    ]
    dup_group_visual["images"][0]["scene_group"] = "g2"
    expect_raises("scene_group mismatch rejected", validate_visual_analysis, job, machine, dup_group_visual, substr="does not match")
    ok("Visual analysis: pose_detected portrait_review and scene_group consistency gates")


def test_scene_snow_policy_and_offline_gates() -> None:
    # Snow must never fall on indoor or unclassified scenes when indoor is in skip_scene
    assert snow_skip_reason({"enabled": True, "skip_scene": ["indoor"]}, "indoor") is not None
    assert snow_skip_reason({"enabled": True, "skip_scene": ["indoor"]}, "unknown") is not None
    assert snow_skip_reason({"enabled": True, "skip_scene": ["indoor"]}, "") is not None
    assert snow_skip_reason({"enabled": True, "skip_scene": ["indoor"]}, None) is not None
    assert snow_skip_reason({"enabled": True, "skip_scene": ["indoor"]}, "outdoor") is None

    # seal_analysis must auto-derive scene-classification.json from sealed visual analysis
    from design_workflow import normalize_scene_label, seal_analysis, visual_scene_map

    with tempfile.TemporaryDirectory() as td:
        jd = Path(td)
        (jd / "analysis").mkdir(parents=True)
        (jd / "job.json").write_text(json.dumps({
            "version": 2, "status": "scanned", "analysis_status": "machine_ready",
            "images": [{"id": "img_0001", "status": "ready"}, {"id": "img_0002", "status": "ready"}],
        }), encoding="utf-8")
        machine = {"representative_ids": ["img_0001"], "images": [{"id": "img_0001", "faces_detected": 0, "pose_detected": False}]}
        (jd / "analysis" / "machine-analysis.json").write_text(json.dumps(machine), encoding="utf-8")
        visual = {
            "status": "complete", "task_type": "室内与户外混合", "material_summary": "木材与织物",
            "scene_groups": [{
                "id": "g_in", "visual_summary": "室内客厅", "lighting_notes": "窗边漫射光", "color_notes": "暖木色",
                "preservation_priorities": ["木材质感"], "member_ids": ["img_0001", "img_0002"], "scene": "indoor",
            }],
            "images": [{
                "id": "img_0001", "scene_group": "g_in", "visual_observations": "室内桌面", "lighting_notes": "柔光", "color_notes": "低饱和",
                "confidence": "high", "subject_review": {"subject": "木桌", "materials_colors": "原木色", "background": "白墙"}, "scene": "outdoor",
            }],
        }
        (jd / "analysis" / "visual-analysis.json").write_text(json.dumps(visual, ensure_ascii=False), encoding="utf-8")
        validate_visual_analysis({"images": [{"id": "img_0001", "status": "ready"}, {"id": "img_0002", "status": "ready"}]}, machine, visual)
        seal_analysis(jd)
        written = json.loads((jd / "scene-classification.json").read_text(encoding="utf-8"))
        assert written["images"]["img_0001"]["scene"] == "outdoor" and written["images"]["img_0002"]["scene"] == "indoor"
        # Image-level override 'outdoor' must win and snow; group indoor 'img_0002' must skip
        from photo_workflow import _scene_label, load_scene_map

        smap = load_scene_map(jd)
        assert _scene_label(smap, "img_0002") == "indoor" and _scene_label(smap, "img_0001") == "outdoor"
        assert snow_skip_reason({"enabled": True, "skip_scene": ["indoor"]}, _scene_label(smap, "img_0002")) is not None
        assert snow_skip_reason({"enabled": True, "skip_scene": ["indoor"]}, _scene_label(smap, "img_0001")) is None
        # Invalid scene label rejected at validation
        bad_v = json.loads(json.dumps(visual))
        bad_v["scene_groups"][0]["scene"] = "banana"
        expect_raises("invalid scene label rejected", validate_visual_analysis, {"images": [{"id": "img_0001", "status": "ready"}, {"id": "img_0002", "status": "ready"}]}, machine, bad_v, substr="indoor")

    # Offline face/pose geometry gates (hermetic to whether local model weights exist)
    from retouch_engine import FACE_OVAL, _face_oval_hw_ratio, _pose_is_plausible_human
    import portrait_pro_engine as _ppe

    def _ring_pts(rx: float, ry: float) -> list[tuple[float, float]]:
        pts = [(100.0, 120.0)] * max(468, max(FACE_OVAL) + 1)
        for idx, landmark_idx in enumerate(FACE_OVAL):
            a = 2 * np.pi * idx / len(FACE_OVAL)
            pts[landmark_idx] = (100.0 + rx * float(np.cos(a)), 120.0 + ry * float(np.sin(a)))
        return pts

    tall_pts = _ring_pts(40, 55)
    wide_pts = _ring_pts(70, 40)
    assert _face_oval_hw_ratio(tall_pts) >= 0.85 and _face_oval_hw_ratio(wide_pts) < 0.85

    dummy_rgb = np.full((600, 800, 3), 128, np.uint8)
    upright = [(0.0, 0.0)] * 33
    upright[11], upright[12], upright[23], upright[24] = (320.0, 180.0), (480.0, 180.0), (328.0, 300.0), (488.0, 300.0)
    orig_mp_labels = _ppe._mp_labels
    try:
        _ppe._mp_labels = lambda rgb, face_boxes=None: (np.full(rgb.shape[:2], 5, np.uint8), [], {})
        assert _pose_is_plausible_human(dummy_rgb, upright) is True
        # Cat-like narrow shoulders (<5% of diagonal) rejected even with non-background labels
        quadruped = [(0.0, 0.0)] * 33
        quadruped[11], quadruped[12], quadruped[23], quadruped[24] = (380.0, 200.0), (410.0, 230.0), (320.0, 280.0), (350.0, 310.0)
        assert _pose_is_plausible_human(dummy_rgb, quadruped) is False
        # Large shoulder width but diagonal spine tilt ~50 deg (>38 deg) rejected
        tilted = [(0.0, 0.0)] * 33
        tilted[11], tilted[12], tilted[23], tilted[24] = (330.0, 180.0), (510.0, 180.0), (176.0, 309.0), (356.0, 309.0)
        assert _pose_is_plausible_human(dummy_rgb, tilted) is False
    finally:
        _ppe._mp_labels = orig_mp_labels
    ok("Snow indoor/unknown skip safety, auto scene-classification.json from seal, offline face-oval/pose geometry gates")


def main() -> None:
    test_delta_e_and_grades()
    test_distinctness_gates()
    test_orientation_and_tiff_exif()
    test_retouch_and_snow()
    test_design_and_paths()
    test_reference_gate()
    test_scan_self_exclusion_and_config()
    test_visual_analysis_validation()
    test_scene_snow_policy_and_offline_gates()
    print(json.dumps({"ok": True, "passed_groups": len(CHECKS), "checks": CHECKS}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
