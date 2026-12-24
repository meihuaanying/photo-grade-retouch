# 方案 JSON 格式（严格 v2）

传给 `photo_workflow.py propose --schemes <path>` 的文件，顶层可以是方案列表 `[...]`，也可以是对象 `{"schemes": [...]}`。
- **数量**：严格 v2 必须为 **2–4 套**（推荐 3 套）。
- **`id`**：字符串，**1–64 字符，正则 `^[A-Za-z0-9_-]+$`**（如 `s1_natural_restore`、`s2_jp_airy_blue`）。**中文名放在 `name` 字段里**，`id` 里不要写中文或空格或斜杠（它是落盘文件名的一部分）。
- **`name`**：给用户看的中文方案名（如 `"方案一 自然质感还原"`）。

## 一、方案顶层完整示例

```json
{
  "id": "s1_natural_restore",
  "name": "方案一 自然质感还原",
  "analysis_digest": "<从 job.json 读取的 analysis_digest，64位sha256>",
  "reference_ids": ["ref_xhs_jp_portrait", "ref_xhs_food", "ref_xhs_cat"],
  "auto_exposure": false,
  "grade": {
    "exposure": 0.08,
    "contrast": 10,
    "highlights": -24,
    "shadows": 12,
    "whites": -3,
    "blacks": -4,
    "temperature": 2,
    "tint": 0,
    "vibrance": 12,
    "saturation": 2,
    "clarity": 3,
    "grain": 3,
    "skin_protection": 0.7,
    "split_tone": {"shadows": "#2C3A4A", "highlights": "#FFF0DC", "strength": 10}
  },
  "retouch": {
    "engine": "professional",
    "semantic": "mediapipe",
    "blemish": 0.32,
    "smoothing": 0.20,
    "even_tone": 0.24,
    "dodge_burn": 0.28,
    "under_eye": 0.2,
    "feature_clarity": 0.25,
    "hair_detail": 0.22,
    "hair_finish": 0.2,
    "cloth_finish": 0.18,
    "body_skin_finish": 0.2,
    "background_finish": 0.1,
    "face_slim": 0.0,
    "nose_slim": 0.0,
    "eye_enlarge": 0.0,
    "body_slim": 0.0,
    "normal_relight": 0.0,
    "identity_guard": 1.0
  },
  "scene_overrides": {
    "g_food": {
      "retouch": {},
      "grade": {"exposure": 0.10, "temperature": 10, "vibrance": 22, "contrast": 14, "highlights": -18}
    },
    "g_pet": {
      "retouch": {},
      "grade": {"temperature": -4, "tint": 2, "hsl": {"yellow": {"saturation": -25}}}
    }
  },
  "design": {
    "intent": "……（≥8字，具体说明这套风格要让这组照片达到什么视觉感受）",
    "reference_basis": "……（≥8字，明确写出参考了 reference_ids 中哪几篇、作者的什么参数思路、如何按本次原片明暗色温折算）",
    "risks": "……（≥8字，写出可能的偏色/溢出/肤质变平风险及如何规避）",
    "tone_plan": {
      "blacks": "……（≥4字）",
      "midtones": "……（≥4字）",
      "highlights": "……（≥4字）",
      "subject_background": "……（≥4字）"
    },
    "color_plan": {
      "white_balance": "……（≥4字）",
      "key_colors": "……（≥4字）",
      "saturation": "……（≥4字）",
      "harmony": "……（≥4字）"
    },
    "region_plan": {
      "skin_or_subject": "……（≥4字）",
      "clothing_or_material": "……（≥4字）",
      "background": "……（≥4字）"
    },
    "portrait_plan": {
      "skin": "……（≥4字）",
      "features": "……（≥4字）",
      "hair": "……（≥4字）",
      "body": "……（≥4字）",
      "geometry": "……（≥4字，说明默认全0或用户指定项）"
    },
    "scene_plans": {
      "g_portrait": {
        "tone": "……（≥4字）",
        "color": "……（≥4字）",
        "regions": "……（≥4字）",
        "retouch": "……（≥4字）",
        "portrait_geometry": "……（≥4字，有人/姿态组必填）"
      },
      "g_food": {
        "tone": "……（≥4字）",
        "color": "……（≥4字）",
        "regions": "……（≥4字）",
        "retouch": "……（≥4字）"
      }
    }
  }
}
```

## 二、字段门禁细则（逐条来自源码）

1. **`analysis_digest`**：必须与 `seal-analysis` 后 `<job>/job.json` 中的 `analysis_digest` 完全相同。任何视觉分析修改后必须重新 `seal-analysis` 并把新 digest 写进所有方案。
2. **`reference_ids`**：非空数组，且每个 id 必须在 `analysis/reference-research.json` 通过校验的参考 `id` 集合内。允许不同方案引用不同的参考子集（例如方案一引用自然通透参考、方案二专门引用日系清透与韩女参考），但各方案的 `reference_ids` 不必强行覆盖全部组——**全局参考文件里所有参考 `matched_scene_groups` 的并集**覆盖全部组即可。
3. **`grade` / `scene_overrides` / `image_overrides`**：
   - `grade` 键与范围详见 `references/color-theory.md`（16 个 `DEFAULT_GRADE` 键 + `skin_protection` + `regions`）。`propose` 会按每个场景组的代表图合并 `scene_overrides[gid].grade` 后跑 `validate_grade_overrides` 与 `grade_has_effective_adjustment`（外加方案顶层 `auto_exposure` 若有效也算）。
   - **`scene_overrides`**：key 只能是已定义的 `scene_groups` id；每个值只能包含以下 5 个键的任意子集（多写别的键直接报错）：
     `{"grade": {...}, "retouch": {...}, "auto_exposure": ..., "snow": {...}, "color_quality": {...}}`（`scheme_for_record` 使用 `deep_merge` 深合并覆盖顶层同名方案字段）。`grade` 也是深合并，所以组内写少量差异化键即可覆盖对应键。
     - 注：`auto_exposure` 支持布尔或引擎要求的配置对象（开启自动主体/全局曝光补偿时以 `photo_workflow` 实现为准，不确定时写 `false` 或省略，手动 `exposure` 已足够可控）。
   - **`image_overrides`**（可选）：key 为已知 `image_id`，允许子键同样是上述 5 个（用于对同组中某张特殊明暗原片单独微调曝光，避免整组一刀切）。
4. **`retouch` 严格校验**：所有组（含 `scene_overrides` 里与顶层 `retouch` 深合并后的结果）都会通过 `validate_retouch_overrides(strict_v2=True)`：必须 `engine="professional"`（或省略默认 professional），参数范围见 `references/professional-retouch.md`。
   - **非人像组彻底关闭精修的标准模板**：由于 `scene_overrides` 用 `deep_merge` 深合并，非人组写 `"retouch": {}` 会**继承顶层所有精修参数**（导致衣物/背景参数仍可能改动像素并被标 `retouch_applied=True`）！要彻底关闭精修，请在非人组 `scene_overrides[gid]["retouch"]` 写下面这份全零强度模板（技能图像数组统一为 `0~1` float32；已实测在标准 `0~1` 输入下对汉堡、猫、客厅、物件等非人素材输出与输入逐值相等，`max diff = 0.0`）：
     ```json
     {
       "engine": "professional", "semantic": "mediapipe",
       "blemish": 0, "smoothing": 0, "even_tone": 0, "brightness": 0, "texture": 1.0,
       "dodge_burn": 0, "under_eye": 0, "feature_clarity": 0, "hair_detail": 0, "hair_finish": 0,
       "cloth_finish": 0, "body_skin_finish": 0, "background_finish": 0,
       "face_slim": 0, "nose_slim": 0, "eye_enlarge": 0, "body_slim": 0,
       "normal_relight": 0, "identity_guard": 1.0
     }
     ```
   - 同理，`color_quality` 门禁在 `_process_pixels` 中对每组检查三项指标（只允许收紧阈值，不能放宽）：
     - `highlight_clip`：`highlight_clip_increase_pct` ≤ `max_highlight_clip_increase`（默认 8.0）；
     - `shadow_clip`：`shadow_clip_increase_pct` ≤ `max_shadow_clip_increase`（默认 5.0）——**深色背景猫毛/夜景人像注意别用负 `blacks` 配重蓝分离把暗部压死黑**，浅调风格用正 `blacks`（如 +4）抬黑位更安全；
     - `saturation_volume`：`saturation_drop_ratio` ≤ `max_saturation_drop_ratio`（默认 0.30）——低饱和杂志风若把饱和度拉得过猛导致平均饱和度掉超 30% 会被拦下。
5. **`snow` 对象**：常用键 `enabled`（bool）、`density`（数值，0–1 区间合理密度如 0.15–0.45，单调点乘核验见单测）、`skip_scene`（字符串数组，室内策略写 `["indoor"]`）。
   - `snow_engine.snow_skip_reason` 规则：
     - 场景归一化后为 `"indoor"` 且 `"indoor"` 在 `skip_scene` 中 → 跳过（原因 `scene_indoor_skipped`）；
     - `"indoor"` 在 `skip_scene` 中，而当前图场景标签为 `""` / `"unknown"` / `"unclassified"` / `"none"` → **保守跳过**（原因 `scene_unclassified_skipped_indoor_policy`），宁可未标注户外不加雪，绝不冒室内飘雪风险；
     - `scene` 为 `"outdoor"` → 正常加雪。
   - 场景标签由 `visual-analysis.json` 各组 `scene`（或单图覆盖 `scene`）在 `seal-analysis` 时自动写入 `scene-classification.json` 和 `job["images"][i]["scene"]`。`scene-classification.json` 的 `analysis_digest` 与封存一致且其摘要计入 `compute_base_input_fingerprint` 与审批 payload。
6. **`design` 文本门禁**：
   - `intent`、`reference_basis`、`risks` 最少 **8** 字；`tone_plan`/`color_plan`/`region_plan`/`portrait_plan`/`scene_plans` 内的具体字段每项最少 **4** 字。
   - 禁止整段文字去掉空格标点符号后**等于**以下占位词（大小写不敏感）：`默认`、`无`、`暂无`、`待定`、`略`、`同上`、`常规`、`正常`、`随意`、`看情况`、`未知`、`无要求`、`n/a`、`na`、`none`、`null`、`nil`、`tbd`、`todo`、`test`、`placeholder`。写完整句子自然不会误触。
   - `scene_plans` 的键集合**必须恰好等于**全部场景组 id（不能多写不存在的组，也不能漏组）。
   - 若某组在 `machine-analysis` 中 `faces_detected > 0` 或 `pose_detected` 为 true（或视觉分析写了 `portrait_review`），该组 `scene_plans[gid]` 必须含非空 `portrait_geometry` 字段；同时顶层 `design.portrait_plan` 五个键都必填（v2 统一要求写全，纯非人题材也写“本组无人像仅用于全局规范说明”之类的具体内容）。
7. **输入指纹与审批失效保护**：
   - `propose` 计算每张图的基础输入指纹（含原文件、清理蒙版路径与内容、场景标签 `scene-classification.json` 等）写入 `preview-manifest.json`。
   - 任何在 `propose` 之后对蒙版、`scene-classification.json`、参考文件、方案文件的修改，都会在 `deliver-previews` / `approve` / `finalize` 阶段被哈希或指纹校验拦截。修改后请重新 `propose`（若动了视觉分析/蒙版路径并影响封存或场景映射，先重新 `seal-analysis` 和 `mask_engine.py approve` 再 `propose`）。
