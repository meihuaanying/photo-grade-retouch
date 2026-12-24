# 通用摄影分析与方案设计（v2 强制流程）

本流程适用于人像写真、婚礼、旅拍、街拍、亲子、产品、美食、建筑、风景及其他摄影素材。题材名称只是描述，不对应固定预设；每次必须重新分析实际图像。

## 不可跳过的顺序

`scan → machine-analysis → 实际看图并写 visual-analysis → seal-analysis → 方案设计与 propose → 实际交付每套对应效果图 → deliver-previews → 用户选择/反馈 → approve → finalize → 全量质检`

- 新 `scan` 默认 `workflow_version=2`。未完成并封存分析时，`propose` 直接拒绝。
- 方案必须带相同的 `analysis_digest`。分析或源图在确认后改变，批量处理会锁定。
- v1 仅用于继续既有旧任务或旧回归，不得为了省事给新任务显式降级。

## 1. 代表图与场景组

1. 扫描后先看全部预览或联系表，不只看首、中、尾三张。
2. 按真实内容划分场景组：题材、地点、光线、色温、室内外、逆光/顺光、人物可见程度或产品材质发生变化时，应考虑分组。
3. 每组至少选一张详细代表图，总共 1–8 张；复杂文件夹应增加代表图，而不是强行归入一个组。
4. 每张照片必须且只能属于一个场景组。场景 ID 由本次素材决定，不使用固定的圣诞、夜景等模板。

```powershell
python scripts\design_workflow.py machine-analysis --job "任务目录" --ids img_0001,img_0008,img_0020
```

机器分析输出全局亮度、分位曝光、RGB/Lab、HSV 饱和度、剪裁、主色板，以及能检测到人物时的脸部质量、皮肤、头发、衣物、主体和背景区域指标。机器指标只是证据，不替代人眼判断光线方向、材质、美感和蒙版可信度。

## 2. `analysis/visual-analysis.json`

必须实际查看代表图、分区图和全组预览后编写。顶层字段：

- `status: "complete"`、`task_type`、`material_summary`。
- `scene_groups`：每组包含 `id/member_ids/visual_summary/lighting_notes/color_notes/preservation_priorities`。
- `images`：覆盖全部代表图。每张包含 `id/scene_group/visual_observations/lighting_notes/color_notes/confidence/subject_review`。
- `subject_review` 包含 `subject/materials_colors/background`；检测到人脸时还必须有 `portrait_review`，包含 `skin/features/hair/body_clothing/geometry`。
- 可选 `reference_research`：只记录真实检索到的参考；未检索或失败要如实写，不能编造热度。

```json
{
  "status": "complete",
  "task_type": "mixed / portrait / landscape / product / 其他实际描述",
  "material_summary": "本批素材的题材、拍摄条件和主要差异",
  "scene_groups": [
    {
      "id": "window_portrait",
      "member_ids": ["img_0001", "img_0002"],
      "visual_summary": "人物位于窗边，脸部与窗外光比大",
      "lighting_notes": "主光来自画面左侧，脸部右侧阴影明显",
      "color_notes": "室内暖光与窗外冷光并存，红衣需要保护",
      "preservation_priorities": ["身份与五官", "红衣细节", "窗外高光"]
    }
  ],
  "images": [
    {
      "id": "img_0001",
      "scene_group": "window_portrait",
      "visual_observations": "三分侧脸，头发遮挡一侧面部",
      "lighting_notes": "左侧软光，脸部右侧偏暗，窗外接近高光边界",
      "color_notes": "肤色略偏绿，红衣饱和度高，背景为暖木色",
      "confidence": "medium：遮挡侧参数需保守",
      "subject_review": {
        "subject": "三分侧脸人物",
        "materials_colors": "红色针织衣物、深发色、自然肤色",
        "background": "暖木背景与冷色窗光"
      },
      "portrait_review": {
        "skin": "局部油光与眼下阴影，保留毛孔",
        "features": "遮挡侧不大眼、不改鼻形",
        "hair": "只改善发丝层次，不改变发型",
        "body_clothing": "躯干不完整，不做形体几何，保护针织纹理",
        "geometry": "本张关闭脸形和五官几何"
      }
    }
  ]
}
```

完成后封存：

```powershell
python scripts\design_workflow.py seal-analysis --job "任务目录"
```

## 3. 方案设计，不是套风格名

每套方案必须有 `analysis_digest` 和 `design`：

- `intent/reference_basis/risks`：视觉目标、真实参考依据、主要风险。
- `tone_plan`：`blacks/midtones/highlights/subject_background`，分别说明黑位、中间调、高光和主体—背景分离。
- `color_plan`：`white_balance/key_colors/saturation/harmony`，说明白平衡、关键固有色、饱和度体积和色彩关系。
- `region_plan`：`skin_or_subject/clothing_or_material/background`，说明各区域保护或调整方向。
- 有人脸时必须有 `portrait_plan`：`skin/features/hair/body/geometry`，与实际代表图分析对应。
- `scene_plans` 必须逐场景组覆盖，键集合与全部分析场景组完全一致；每组写 `tone/color/regions/retouch`，有人像的组另写 `portrait_geometry`。不能只写一份通用说明覆盖不同光线或题材。

至少提供 2–3 套真正不同的方向。`propose` 会对代表图实际渲染结果计算 Lab 差异和 RGB 差异；过于接近时拒绝交付方案板。用户明确要求只做精修强度 A/B 时，可在方案文件顶层显式设置 `distinctness.enabled=false`，不能用此开关掩盖本应不同的调色方案。

## 4. 场景与单张覆盖

```json
"scene_overrides": {
  "window_portrait": {
    "auto_exposure": {"mode": "subject", "target_region": "skin", "target_median": 0.46, "strength": 0.35, "min": -0.15, "max": 0.25, "fallback": "global"},
    "grade": {"regions": {"skin": {"temperature": 2, "vibrance": 2}}},
    "retouch": {"face_slim": 0, "eye_enlarge": 0}
  }
},
"image_overrides": {
  "img_0007": {"grade": {"highlights": -18}}
}
```

合并顺序：基础方案 → 场景覆盖 → 单张覆盖。预览和批量使用同一合并逻辑。

## 5. 区域调色与主体曝光

`grade.regions` 支持 `background/subject/clothing/hair/skin`，区域内部使用普通 grade 参数。顺序为背景→主体→衣物→头发→皮肤；预览与批量一致。

- `skin_protection`：0–1，在全局调色后把有限比例的原皮肤像素混回，降低肤色被全局风格带偏的风险；随后仍可执行独立皮肤区域调色。
- `auto_exposure.mode: "global"` 使用扫描时全图中位数；`"subject"` 使用当张实际人物分区，可设 `target_region: "subject" 或 "skin"`。
- 主体曝光找不到区域时默认报错；只有明确写 `fallback: "global"` 才允许回退并记录。
- 单个区域缺失会写入 `missing_reported`；`on_missing: "error"` 可直接失败。所有配置区域都无法执行时整张照片失败，不能静默交付。
- 非人像素材可使用全局、亮度和材质导向调色。没有可靠人物/主体区域时，不伪造皮肤、衣物或主体蒙版；需要更复杂非人物主体蒙版时，应先准备并审核真实蒙版，再进入方案。

`.cube` 只包含全局基础风格，不包含逐张曝光、人物分区、几何精修或雪花；不能把 LUT 说成完整方案。

## 6. 预览与批量门禁

- 未知 grade 键、未知 HSL 色域或 HSL 子键立即报错；`aqua` 明确归一到 `cyan`，不再静默跳过。
- 默认检查高光剪裁增加不超过 8 个百分点、平均饱和度下降比例不超过 30%。刻意低饱和、高调或剪影方案可在 `color_quality` 中明确调整阈值，并必须在设计理由和预览中说明。
- 专业精修继续执行人脸数、身份关键点、纹理、语义和变化预算门禁。
- **每套方案都必须附对应当前方案参数真实渲染的前后效果图，不能只给风格名、参数或网络参考图。** 每套覆盖全部代表图、每个场景组至少一张；总览只用于横向比较，不能替代逐场景组效果图。有人脸且有可靠局部区域时，同时生成并交付统一裁切的人像细节图。
- `preview-manifest.json` 记录方案摘要、代表图 ID、场景组、效果图路径、尺寸和 SHA-256；`propose` 后必须重新读取图片验证。任何图片缺失、损坏、错组或被改动都会锁定批准。
- 必须通过客户端实际交付这些图片供用户查看，再运行 `deliver-previews --confirmation "实际交付内容"`。只提供本地路径、只描述效果或仅执行命令都不算交付。该确认会绑定到批准令牌，重新 `propose` 后必须重新交付。
- 联网参考图是风格依据，不是本方案的效果证明；若一并展示，应明确标注“参考案例”和真实来源，不能与当前照片的实际效果图混淆。
- 用户确认只覆盖所选方案、当前分析摘要、当前效果图交付清单、当前源图和蒙版。修改任何一项都需要重新确认。
- 批量后逐张重读最终 JPEG/TIFF，核验尺寸、方向、EXIF、GPS、MakerNotes 和 ICC；源文件没有的字段单独说明，不伪称保留。

## 7. 独立回归

```powershell
python scripts\design_self_test.py --out "新的测试目录" --portrait "公开测试人像.png"
```

该回归使用三类合成题材与公开人像，验证未分析锁定、参数报错、区域实际执行、场景覆盖、主体曝光、方案差异、逐方案/逐场景效果图、未交付批准锁、损坏图片拒绝、交付确认、最终尺寸和元数据。合成图只用于流程回归，不等同于证明所有真实题材都已达到同一美学水平；每种新题材仍需代表图效果图预览和用户确认。
