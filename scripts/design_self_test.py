#!/usr/bin/env python3
"""Strict v2 end-to-end regression with real MediaPipe and Big-LaMa cache consistency.

Only uses synthetic images and official public fixtures; never touches user photo folders.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from color_engine import read_rgb, save_rgb
from design_workflow import machine_analysis, seal_analysis, validate_visual_analysis
from io_utils import atomic_write_json, sha256_file
from mask_engine import approve_masks
from metadata_engine import find_exiftool, read_metadata, run_exiftool
import photo_workflow
from photo_workflow import (
    approve,
    confirm_previews_delivered,
    finalize,
    load_job,
    propose,
    save_job,
    scan,
)
from reference_research import fixture_reference_data
from self_test import make_test_photo
from test_fixtures import ensure_fixture
from runtime_config import TOOL_HOME

CHECKS: list[str] = []


def ok(name: str) -> None:
    CHECKS.append(name)
    print(f"PASS  {name}", flush=True)


def require(cond: bool, message: str) -> None:
    if not cond:
        raise AssertionError(message)


def expect_raises(label: str, fn, *args, substr: str | None = None, **kwargs):
    try:
        fn(*args, **kwargs)
    except (ValueError, RuntimeError, AssertionError) as exc:
        if substr is not None and substr.lower() not in str(exc).lower():
            raise AssertionError(f"{label}: raised {type(exc).__name__} {str(exc)!r}, expected {substr!r}") from exc
        ok(f"reject: {label}")
        return
    raise AssertionError(f"{label}: expected failure but succeeded")


def write_schemes(path: Path, schemes: list[dict]) -> Path:
    atomic_write_json(path, {"schemes": schemes})
    return path


def design_block(scene_ids: list[str]) -> dict:
    return {
        "intent": "依据明度直方图与材质固有色制定低长调分离方向",
        "reference_basis": "参考检索到的自然光与清透风格案例的明暗和冷暖分配",
        "risks": "避免暗部死黑与皮肤饱和度过高导致蜡黄失真",
        "tone_plan": {"blacks": "保留暗部层次不死黑", "midtones": "中调分离主体与背景层次", "highlights": "柔化高光不过曝", "subject_background": "主体明暗与背景拉开"},
        "color_plan": {"white_balance": "白平衡做有依据的冷暖微调", "key_colors": "保留皮肤或材质固有色", "saturation": "饱和度克制避免溢出", "harmony": "阴影与高光冷暖协调统一"},
        "region_plan": {"skin_or_subject": "主体色彩微对比增强", "clothing_or_material": "衣物材质纹理保留", "background": "背景饱和度略降突出主体"},
        "portrait_plan": {
            "skin": "匀肤保留真实皮肤纹理不磨皮过度",
            "features": "保留原生五官比例只提局部清晰度",
            "hair": "发丝微细节增强不糊成一片",
            "body": "体态轮廓自然不变形整理衣物",
            "geometry": "全部脸型五官身形几何参数设为零",
        },
        "scene_plans": {
            sid: {
                "tone": "场景明度关系保持真实通透",
                "color": "冷暖方向贴合该方案定位",
                "regions": "主体与背景分区对比控制",
                "retouch": "几何参数保持全 0，仅做皮肤纹理与光影精修",
                "portrait_geometry": "脸型五官身形几何参数全部为零",
            }
            for sid in scene_ids
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=None, help="New output directory (default: TOOL_HOME/self-test/strict_v2_<ts>)")
    parser.add_argument("--portrait", default=None, help="Official public portrait fixture path")
    args = parser.parse_args()

    root = Path(args.out) if args.out else Path(TOOL_HOME) / "self-test" / f"strict_v2_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    require(not root.exists(), f"Output directory already exists: {root}")
    input_dir = root / "input"
    job_dir = root / "jobs" / "strict_job"
    input_dir.mkdir(parents=True)

    portrait_src = Path(args.portrait) if args.portrait else ensure_fixture("portrait")
    portrait_dst = input_dir / "公开测试人像.jpg"
    shutil.copy2(portrait_src, portrait_dst)

    # Three synthetic non-portrait scenes with different palettes + a known "clutter" magenta patch
    make_test_photo(input_dir / "合成场景_暖色.jpg", 21)
    make_test_photo(input_dir / "合成场景_冷色.jpg", 22)
    clutter_file = input_dir / "合成杂物清理测试.jpg"
    make_test_photo(clutter_file, 23)
    with Image.open(clutter_file) as im:
        synth_w, synth_h = im.size
    box = [12, 12, min(72, synth_w // 3), min(62, synth_h // 3)]  # x0,y0,x1,y1

    clutter_rgb = np.asarray(Image.open(clutter_file).convert("RGB")).copy()
    clean_interior_ref = clutter_rgb[box[1] + 8:box[3] - 8, box[0] + 8:box[2] - 8].copy()
    clutter_rgb[box[1]:box[3], box[0]:box[2]] = (255, 0, 255)
    Image.fromarray(clutter_rgb).save(clutter_file, quality=96)

    all_files = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    for idx, f in enumerate(all_files):
        run_exiftool([
            "-overwrite_original", "-EXIF:Make=SkillTestCamera", "-EXIF:Model=RegressionBody",
            f"-EXIF:DateTimeOriginal=2026:12:20 09:3{idx}:00", "-EXIF:Orientation#=1", str(f),
        ])

    scan(input_dir, job_dir, workflow_version=2, self_test=True)
    _, job = load_job(job_dir)
    all_ids = [r["id"] for r in job["images"]]
    require(len(all_ids) == 4 and job["self_test"] is True, "Expected 4 self-test images")

    # Unsealed propose must be rejected before any schemes are accepted
    expect_raises("propose before machine/visual analysis", propose, job_dir, write_schemes(root / "pre.json", []), True, substr="analysis")

    machine = machine_analysis(job_dir, ids=all_ids)
    machine_disk = json.loads((job_dir / "analysis" / "machine-analysis.json").read_text(encoding="utf-8"))
    rep_ids = [m["id"] for m in machine_disk["images"]]

    portrait_rid = next(r["id"] for r in job["images"] if r["source"] == str(portrait_dst.resolve()))
    group_for = {rid: ("g_portrait" if rid == portrait_rid else "g_scene") for rid in all_ids}
    group_ids = ["g_portrait", "g_scene"]
    details = []
    machine_by_id = {m["id"]: m for m in machine_disk["images"]}
    for r in job["images"]:
        rid = r["id"]
        m = machine_by_id.get(rid, {})
        item = {
            "id": rid,
            "scene_group": group_for[rid],
            "visual_observations": "公开测试人像五官与衣物清晰可见" if rid == portrait_rid else "合成色块明暗层次与边缘锐利纹理",
            "lighting_notes": "室内侧向柔光分布" if rid == portrait_rid else "模拟光线明暗分布均匀",
            "color_notes": "暖肤色与中性背景对比" if rid == portrait_rid else "多色色块饱和度中高分布",
            "confidence": "high",
            "subject_review": {
                "subject": "公开测试人像人物" if rid == portrait_rid else "合成场景色块纹理",
                "materials_colors": "肤色与织物棉质色彩" if rid == portrait_rid else "高饱和色块固有色",
                "background": "柔和虚化背景色块" if rid == portrait_rid else "渐变与几何背景纹理",
            },
        }
        if m.get("faces_detected", 0) > 0 or m.get("pose_detected"):
            item["portrait_review"] = {
                "skin": "皮肤保留细腻纹理轻匀肤色", "features": "五官比例不动保留真实神态",
                "hair": "发丝清晰不糊成一片", "body_clothing": "衣物轮廓与细节保留", "geometry": "全部几何修饰参数为零",
            }
        details.append(item)

    visual = {
        "status": "complete",
        "task_type": "公开测试人像与合成场景的严格流程回归",
        "material_summary": "包含人物皮肤织物与合成高饱和色块",
        "scene_groups": [
            {"id": "g_portrait", "visual_summary": "室内侧光人像组", "lighting_notes": "侧光柔和", "color_notes": "肤色暖调", "preservation_priorities": ["皮肤纹理", "五官身份"], "member_ids": [r["id"] for r in job["images"] if group_for[r["id"]] == "g_portrait"]},
            {"id": "g_scene", "visual_summary": "多色合成场景组", "lighting_notes": "分布均匀", "color_notes": "高饱和色块", "preservation_priorities": ["边缘锐度", "色块固有色"], "member_ids": [r["id"] for r in job["images"] if group_for[r["id"]] == "g_scene"]},
        ],
        "images": [d for d in details if d["id"] in rep_ids],
    }
    # Ensure visual images list matches machine representative_ids exactly
    require(set(d["id"] for d in visual["images"]) == set(rep_ids), "visual details must cover machine representatives")
    atomic_write_json(job_dir / "analysis" / "visual-analysis.json", visual)
    validate_visual_analysis(job, machine_disk, visual)
    sealed = seal_analysis(job_dir)
    analysis_digest = sealed["analysis_digest"]
    ok("machine_analysis + visual analysis validation + seal_analysis on mixed portrait/synthetic batch")

    # Scene map for indoor snow-skip vs outdoor snow
    scene_map_images = {rid: {"scene": ("indoor" if rid == portrait_rid or idx == 0 else "outdoor")} for idx, rid in enumerate(all_ids)}
    atomic_write_json(job_dir / "scene-classification.json", {"images": scene_map_images})

    # Add cleanup mask on the synthetic magenta clutter block
    _, job = load_job(job_dir)
    clutter_rid = next(r["id"] for r in job["images"] if r["source"] == str(clutter_file.resolve()))
    mask_rel = "masks/clutter_manual.png"
    mask_img = Image.new("L", (synth_w, synth_h), 0)
    for yy in range(box[1], box[3]):
        for xx in range(box[0], box[2]):
            mask_img.putpixel((xx, yy), 255)
    (job_dir / "masks").mkdir(parents=True, exist_ok=True)
    mask_img.save(job_dir / mask_rel)
    for r in job["images"]:
        if r["id"] == clutter_rid:
            r["mask_path"] = mask_rel
    job["masks_approved"] = False
    save_job(job_dir, job)

    atomic_write_json(job_dir / "analysis" / "reference-research.json", fixture_reference_data(group_ids))
    ref_ids = ["fixture-ref-1", "fixture-ref-2"]

    natural_retouch = {
        "engine": "professional", "semantic": "auto",
        "blemish": 0.35, "smoothing": 0.22, "even_tone": 0.25, "dodge_burn": 0.30, "feature_clarity": 0.25,
        "face_slim": 0.0, "nose_slim": 0.0, "body_slim": 0.0, "eye_enlarge": 0.0, "normal_relight": 0.0,
    }
    schemes = [
        {
            "id": "warm_film", "name": "方案一 暖调胶片柔雾", "analysis_digest": analysis_digest, "reference_ids": ref_ids,
            "grade": {"exposure": 0.10, "contrast": 12, "temperature": 14, "highlights": -18, "shadows": 12, "saturation": -8, "split_tone": {"shadows": "#2c4a5a", "highlights": "#f0c896", "strength": 18}},
            "retouch": natural_retouch, "design": design_block(group_ids),
        },
        {
            "id": "cool_airy", "name": "方案二 冷调清透高调", "analysis_digest": analysis_digest, "reference_ids": ref_ids,
            "grade": {"exposure": 0.35, "contrast": -6, "temperature": -16, "highlights": -12, "shadows": 22, "whites": 10, "blacks": 8, "saturation": -10, "vibrance": 5},
            "retouch": natural_retouch, "design": design_block(group_ids),
        },
        {
            "id": "teal_winter_snow", "name": "方案三 青橙冷冬（室内不加雪）", "analysis_digest": analysis_digest, "reference_ids": ref_ids,
            "grade": {"exposure": -0.05, "contrast": 20, "temperature": -22, "highlights": -24, "shadows": -10, "saturation": 4, "split_tone": {"shadows": "#1e5a6e", "highlights": "#e8b07a", "strength": 26}},
            "retouch": natural_retouch, "design": design_block(group_ids),
            "snow": {"enabled": True, "density": 0.85, "skip_scene": ["indoor"]},
        },
    ]
    good_path = write_schemes(root / "schemes_good.json", schemes)

    # Invalid design / parameter / scheme count rejections via propose
    expect_raises("1 scheme rejected in v2", propose, job_dir, write_schemes(root / "s1.json", schemes[:1]), True)
    expect_raises("5 schemes rejected in v2", propose, job_dir, write_schemes(root / "s5.json", schemes + [schemes[0], schemes[1]]), True)
    dup_id = json.loads(json.dumps(schemes))
    dup_id[1]["id"] = "WARM_FILM"
    expect_raises("case-colliding scheme id rejected", propose, job_dir, write_schemes(root / "sdup.json", dup_id), True)
    bad_id = json.loads(json.dumps(schemes))
    bad_id[0]["id"] = "../escape"
    expect_raises("path traversal scheme_id rejected", propose, job_dir, write_schemes(root / "sbadid.json", bad_id), True)
    unbound = json.loads(json.dumps(schemes))
    unbound[0]["analysis_digest"] = "wrong-digest"
    expect_raises("unbound analysis_digest rejected", propose, job_dir, write_schemes(root / "sunbound.json", unbound), True)
    no_ref_ids = json.loads(json.dumps(schemes))
    no_ref_ids[0].pop("reference_ids")
    expect_raises("missing reference_ids rejected", propose, job_dir, write_schemes(root / "snoref.json", no_ref_ids), True)
    bad_ref_id = json.loads(json.dumps(schemes))
    bad_ref_id[0]["reference_ids"] = ["ref-does-not-exist"]
    expect_raises("unverified reference_id rejected", propose, job_dir, write_schemes(root / "sbadref.json", bad_ref_id), True)

    # Unapproved cleanup masks block propose
    expect_raises("propose blocked until masks approved", propose, job_dir, good_path, True, substr="masks have not been approved")
    approve_masks(job_dir, "自测确认蒙版仅覆盖合成品红杂物方块，不包含任何专属道具")
    _, job = load_job(job_dir)
    require(job.get("masks_approved") is True, "approve_masks did not set masks_approved")

    # Fixture references without fixture flag must fail (double lock check on propose)
    expect_raises("fixture references rejected when fixture flag omitted", propose, job_dir, good_path, False)

    # 1) Successful real propose (runs MediaPipe professional retouch + Big-LaMa cleanup once into cache)
    props = propose(job_dir, good_path, fixture_references=True)
    _, job = load_job(job_dir)
    require(job["status"] == "awaiting_selection" and not job.get("approved"), "propose must stop at awaiting_selection")
    require(len(props["schemes"]) == 3 and props["distinctness"]["pass"], "3 distinct schemes expected")
    clean_caches = list((job_dir / "work" / "cleaned_cache").glob("*.tif"))
    require(len(clean_caches) >= 1, "LaMa cleanup cache file was not created during propose")

    manifest = json.loads((job_dir / "preview-manifest.json").read_text(encoding="utf-8"))
    require((job_dir / "方案总览.jpg").is_file(), "方案总览.jpg missing")
    snow_items = {it["image_id"]: it for s in manifest["schemes"] if s["id"] == "teal_winter_snow" for it in s["items"]}
    for rid, it in snow_items.items():
        if scene_map_images[rid]["scene"] == "indoor":
            require(it["snow_applied"] is False and bool(it["snow_skipped_reason"]), f"indoor {rid} should skip snow")
        else:
            require(it["snow_applied"] is True, f"outdoor {rid} should apply snow")
    clutter_items = [it for s in manifest["schemes"] for it in s["items"] if it["image_id"] == clutter_rid]
    require(clutter_items and all(it["cleanup_applied"] for it in clutter_items), "cleanup_applied not recorded in previews")
    for s in manifest["schemes"]:
        for it in s["items"]:
            if it["image_id"] == portrait_rid:
                require(len(it.get("detail_images") or []) >= 1, "portrait preview missing face detail image")
    ok("Real propose: 3 distinct schemes, full representative previews + detail images + indoor snow skip + LaMa cleanup")

    # 2) Approval gates and manifest tamper detection (before delivery)
    expect_raises("approve before deliver-previews", approve, job_dir, "warm_film", "用户确认方案一", substr="must be delivered")
    expect_raises("finalize before approve locked", finalize, job_dir, substr="locked")

    eff_rel = manifest["schemes"][0]["items"][0]["effect_image"]
    eff_path = job_dir / eff_rel
    orig_eff_bytes = eff_path.read_bytes()
    try:
        eff_path.write_bytes(b"not an image at all")
        _, j_cur = load_job(job_dir)
        expect_raises("corrupted preview image rejected", photo_workflow.validate_preview_manifest, job_dir, j_cur, "warm_film", substr="not readable")
    finally:
        eff_path.write_bytes(orig_eff_bytes)

    board_path = job_dir / "方案总览.jpg"
    orig_board = board_path.read_bytes()
    try:
        board_path.write_bytes(orig_board + b"tampered")
        _, j_cur = load_job(job_dir)
        expect_raises("tampered overview board rejected", photo_workflow.validate_preview_manifest, job_dir, j_cur, "warm_film")
    finally:
        board_path.write_bytes(orig_board)

    # 3) Failed re-propose must NOT clobber existing proposals, manifest, overview or state
    live_watch = [job_dir / "proposals.json", job_dir / "preview-manifest.json", board_path]
    live_before = {p: sha256_file(p) for p in live_watch}
    near_same = json.loads(json.dumps(schemes))
    for s in near_same:
        s["grade"] = {"contrast": 8}
    fail_path = write_schemes(root / "schemes_fail.json", near_same)
    expect_raises("near-identical schemes fail distinctness gate", propose, job_dir, fail_path, fixture_references=True)
    for p in live_watch:
        require(sha256_file(p) == live_before[p], f"Failed propose overwrote live {p.name}!")
    _, job_after_fail = load_job(job_dir)
    require(job_after_fail["status"] == "awaiting_selection", "Failed propose changed job status")

    # Analysis modified after seal is detected
    vis_path = job_dir / "analysis" / "visual-analysis.json"
    vis_bytes = vis_path.read_bytes()
    try:
        v_mod = json.loads(vis_bytes.decode("utf-8"))
        v_mod["material_summary"] = "篡改后的材质说明内容"
        atomic_write_json(vis_path, v_mod)
        expect_raises("modified visual analysis detected", propose, job_dir, good_path, fixture_references=True, substr="Analysis changed")
    finally:
        vis_path.write_bytes(vis_bytes)
    ok("Staging rollback and sealed-analysis tamper lock verified")

    # 4) Real delivery attestation + approval, followed by source/working_source tamper locks
    confirm_previews_delivered(job_dir, "自测确认已把方案总览与各方案效果图真实发送给用户")
    approve(job_dir, "teal_winter_snow", "用户明确选择方案三青橙冷冬，室内不加雪，其余细节默认保守")
    _, job = load_job(job_dir)
    token_before = job["approval_token"]

    src_rec = next(r for r in job["images"] if r["id"] != clutter_rid)
    src_path = Path(src_rec["source"])
    orig_src_bytes = src_path.read_bytes()
    try:
        Image.fromarray(np.asarray(Image.open(src_path).convert("RGB"))[::-1]).save(src_path, quality=90)
        expect_raises("source changed after approval locks finalize", finalize, job_dir, substr="changed after approval")
    finally:
        src_path.write_bytes(orig_src_bytes)

    # Non-target working_source override binding test (use non-representative or another record)
    non_rep_ids = [r["id"] for r in job["images"] if not r.get("representative")]
    if non_rep_ids:
        _, jw = load_job(job_dir)
        orig_ws = jw["images"][0].get("working_source")
        target_other = jw["images"][0]["source"]
        for r in jw["images"]:
            if r["id"] in non_rep_ids:
                r["working_source"] = str(src_path)
        save_job(job_dir, jw)
        try:
            expect_raises("working_source changed after approval locks finalize", finalize, job_dir, substr="changed after approval")
        finally:
            save_job(job_dir, job)

    # 5) Output path safety rejections
    expect_raises("finalize out_dir traversal rejected", finalize, job_dir, out_dir="../escape")
    expect_raises("finalize internal dir rejected", finalize, job_dir, out_dir="analysis")
    expect_raises("finalize overlapping out/snow rejected", finalize, job_dir, out_dir="final", snow_out_dir="final")

    # 6) Partial finalize (only subset) preserves main status/token/final_output
    _, j_pre_partial = load_job(job_dir)
    require(j_pre_partial["status"] == "approved" and j_pre_partial["approved"] is True, "Pre-partial status not approved")
    old_main_finals = {r["id"]: r.get("final_output") for r in j_pre_partial["images"]}
    rep_part = finalize(job_dir, only=[clutter_rid], out_dir="final")
    require(rep_part["done"] == 1 and rep_part["errors"] == 0 and rep_part["partial"] is True, f"partial run failed: {rep_part}")
    _, j_post_partial = load_job(job_dir)
    require(j_post_partial["status"] == "approved" and j_post_partial["approved"] is True, "Partial run changed approval state")
    require(j_post_partial["approval_token"] == token_before, "Partial run changed approval token")
    require({r["id"]: r.get("final_output") for r in j_post_partial["images"]} == old_main_finals, "Partial run overwrote main final_output")
    ok("Partial only finalize preserves approval token, status and main final_output pointers")

    # 7) Full batch finalize with LaMa monkeypatched to FAIL if re-run (proves cache reuse from preview)
    import lama_engine
    orig_inpaint = lama_engine.inpaint

    def _no_lama_recall(*_a, **_kw):
        raise AssertionError("Big-LaMa was re-run during finalize instead of reusing preview cache")

    lama_engine.inpaint = _no_lama_recall
    try:
        full_rep = finalize(job_dir)
    finally:
        lama_engine.inpaint = orig_inpaint
    require(full_rep["done"] == 4 and full_rep["errors"] == 0 and full_rep.get("partial") is False, f"Full finalize had errors: {full_rep['errors']}")
    _, j_final = load_job(job_dir)
    require(j_final["status"] == "completed", f"Final status {j_final['status']}")

    # EXIF, Orientation=1, dimensions, indoor no-snow, outdoor snow, cleanup removal, canonical pipeline pixel match
    scheme_s3 = json.loads((job_dir / "schemes" / "teal_winter_snow.json").read_text(encoding="utf-8"))
    for r in j_final["images"]:
        out_p = job_dir / r["final_output"]
        require(out_p.is_file(), f"Missing final output {out_p}")
        md = read_metadata(out_p)[0]
        def _tag(name):
            return next((v for k, v in md.items() if k.rsplit(":", 1)[-1] == name), None)
        require(_tag("Make") == "SkillTestCamera", f"EXIF Make lost on {out_p.name}")
        require(_tag("DateTimeOriginal") is not None, f"EXIF DateTimeOriginal lost on {out_p.name}")
        require(int(_tag("Orientation") or 1) == 1, f"Orientation != 1 on {out_p.name}")
        final_arr, _ = read_rgb(out_p)
        src_arr, _ = read_rgb(r["source"])
        require(final_arr.shape[:2] == src_arr.shape[:2], f"Pixel dimensions changed on {out_p.name}: {final_arr.shape} vs {src_arr.shape}")
        canonical = photo_workflow._process_pixels(job_dir, j_final, scheme_s3, r, max_side=None)
        if r["id"] == portrait_rid:
            require(np.abs(canonical["result"] - canonical["graded"]).max() == 0.0, "Snow was applied on indoor portrait!")
            require(canonical["snow_report"]["enabled"] is False, "Indoor snow_report.enabled should be False")
        elif scene_map_images[r["id"]]["scene"] == "outdoor":
            require(canonical["snow_report"]["enabled"] is True, f"Outdoor snow not enabled on {r['id']}")
        diff_canonical = float(np.abs(final_arr - canonical["result"]).mean())
        require(diff_canonical < 0.012, f"Saved final pixels diverge from canonical pipeline on {r['id']}: {diff_canonical}")
        if r["id"] == clutter_rid:
            inside_clean = final_arr[box[1] + 8:box[3] - 8, box[0] + 8:box[2] - 8]
            with Image.open(clutter_file) as im_c:
                scale_x = final_arr.shape[1] / im_c.width
            magenta_area = clutter_rgb[box[1] + 8:box[3] - 8, box[0] + 8:box[2] - 8].astype(np.float32) / 255.0
            removed_diff = float(np.abs(inside_clean - magenta_area).mean())
            require(removed_diff > 0.12, f"Magenta clutter was not removed in final output (diff={removed_diff})")
    ok("Full batch finalize: LaMa cache reused (zero recall), EXIF/dimensions intact, indoor snow-free, outdoor snow, clutter removed, pixels match pipeline")

    # 8) Non-default out_dir partial run + resume tamper repair
    alt_rep = finalize(job_dir, out_dir="final-alt")
    require(alt_rep["done"] == 4 and alt_rep["partial"] is True, "alt out_dir run should be partial and complete")
    _, j_alt = load_job(job_dir)
    require(j_alt["status"] == "completed" and j_alt["approved"] is True, "alt out_dir run changed main state")
    require(all(j_alt["images"][i]["final_output"] == j_final["images"][i]["final_output"] for i in range(len(j_final["images"]))), "alt out_dir clobbered main final_output")

    # Clean resume hits provenance fast-path
    resume_clean = finalize(job_dir, resume=True)
    require(all(item["status"] == "resumed" for item in resume_clean["items"]), "Clean resume did not reuse provenance-verified outputs")
    # Tamper one output's pixels -> resume=True must re-render (status done) and restore clean pixels
    target_out = Path(j_final["images"][0]["final_output"])
    out_full = job_dir / target_out
    clean_arr, _ = read_rgb(out_full)
    tampered = clean_arr.copy()
    tampered[:20, :20] = 0.0
    save_rgb(out_full, tampered)
    resume_fix = finalize(job_dir, resume=True)
    first_item = next(it for it in resume_fix["items"] if it["id"] == j_final["images"][0]["id"])
    require(first_item["status"] == "done", "Tampered output was NOT re-rendered on resume")
    fixed_arr, _ = read_rgb(out_full)
    require(float(np.abs(fixed_arr - clean_arr).mean()) < 0.012, "Re-rendered output pixels do not match clean original")
    ok("resume=True reuses provenance-valid outputs and re-renders pixel-tampered outputs to clean state")

    summary = {
        "ok": True,
        "root": str(root),
        "checks_count": len(CHECKS),
        "checks": CHECKS,
        "distinctness": props["distinctness"],
        "final_outputs": [str((job_dir / r["final_output"]).resolve()) for r in j_final["images"]],
        "overview": str(board_path),
    }
    atomic_write_json(root / "strict-regression-report.json", summary)
    print(json.dumps({"ok": True, "checks_count": len(CHECKS), "root": str(root)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
