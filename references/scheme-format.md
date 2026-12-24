# 方案 JSON

顶层可以是方案数组，或 `{ "schemes": [...], "distinctness": {...} }`。一次最多 4 套，默认 3 套。`id` 只能使用简洁英文/数字/连字符。

v2 新任务必须先完成 `references/analysis-and-design.md` 的分析封存。每套方案必须包含当前 `analysis_digest` 和完整 `design`；缺少任一项会在预览前失败。v1 旧任务仅作兼容。

```json
{
  "schemes": [
    {
      "id": "natural",
      "name": "专业自然",
      "description": "按场景校正光比和色偏，保护肤色、衣物与背景层次",
      "analysis_digest": "seal-analysis 返回的摘要",
      "design": {
        "intent": "保留现场氛围，同时建立自然的主体—背景分离",
        "reference_basis": "本批图像分析；若有联网参考，写真实记录ID",
        "risks": "窗边高光、暗部肤色和红色衣物饱和度",
        "tone_plan": {"blacks": "保留黑位", "midtones": "以皮肤/主体而非全图决定中间调", "highlights": "压回窗外高光", "subject_background": "主体略亮、背景略降饱和"},
        "color_plan": {"white_balance": "校正脸部偏绿，保留冷暖关系", "key_colors": "保护肤色与红衣", "saturation": "保持色彩体积", "harmony": "暖主体与冷背景"},
        "region_plan": {"skin_or_subject": "肤色轻微去绿并提亮", "clothing_or_material": "保护红衣与针织纹理", "background": "背景独立降饱和"},
        "portrait_plan": {"skin": "瑕疵减弱、保留毛孔", "features": "不改变五官", "hair": "增强发丝层次", "body": "不完整躯干不做几何", "geometry": "默认全部关闭"},
        "scene_plans": {
          "window_portrait": {"tone": "主体中间调优先，保护窗外高光", "color": "肤色去绿，背景保留暖木色", "regions": "皮肤与背景分别调整", "retouch": "皮肤光影为主，衣物纹理保护", "portrait_geometry": "侧脸和遮挡，几何全部关闭"}
        }
      },
      "auto_exposure": {
        "mode": "subject",
        "target_region": "skin",
        "target_median": 0.46,
        "strength": 0.35,
        "min": -0.15,
        "max": 0.25,
        "fallback": "global"
      },
      "grade": {
        "exposure": 0.05,
        "temperature": -2,
        "tint": 1,
        "contrast": 5,
        "highlights": -18,
        "shadows": 10,
        "whites": 2,
        "blacks": -2,
        "vibrance": 6,
        "saturation": 0,
        "clarity": 2,
        "fade": 0,
        "grain": 0,
        "skin_protection": 0.65,
        "hsl": {"orange": {"hue": 0, "saturation": -2, "luminance": 2}},
        "split_tone": {"shadows": "#000000", "highlights": "#000000", "strength": 0},
        "regions": {
          "background": {"saturation": -3, "on_missing": "report"},
          "skin": {"temperature": 2, "vibrance": 2, "on_missing": "report"}
        }
      },
      "color_quality": {"max_highlight_clip_increase": 8.0, "max_saturation_drop_ratio": 0.30},
      "retouch": {
        "engine": "professional",
        "semantic": "auto",
        "blemish": 0.50,
        "smoothing": 0.32,
        "texture": 0.96,
        "even_tone": 0.32,
        "brightness": 0.012,
        "dodge_burn": 0.48,
        "under_eye": 0.48,
        "feature_clarity": 0.30,
        "hair_detail": 0.30,
        "hair_finish": 0.18,
        "cloth_finish": 0.18,
        "body_skin_finish": 0.22,
        "face_slim": 0,
        "nose_slim": 0,
        "eye_enlarge": 0,
        "body_slim": 0,
        "normal_relight": 0
      }
    }
  ]
}
```

## grade 参数

基础键以 `scripts/color_engine.py` 的 `DEFAULT_GRADE` 为准，另支持由 `region_color_engine.py` 执行的 `skin_protection` 与 `regions`。未知键、未知 HSL 色域或子键会立即报错，不再静默忽略。

- `exposure`：EV（-3~3）。`temperature/tint`：-100~100，温度为负偏冷、正偏暖，tint 正偏品红。
- `contrast/highlights/shadows/whites/blacks/vibrance/saturation/clarity/fade/grain`：-100~100（fade/grain 为 0~100），是本引擎标度，不是 Lightroom 滑块值。
- `hsl`：`red/orange/yellow/green/cyan/blue/purple/magenta`，每项为 `{hue,saturation,luminance}`。`aqua` 是 `cyan` 的兼容别名，会真实执行。
- `split_tone`：`{shadows:"#RRGGBB",highlights:"#RRGGBB",strength:0~100}`。
- `skin_protection`：0~1，在全局调色后有限混回原皮肤，随后再执行独立皮肤区域；没有人像区域时记录为不适用。
- `regions`：`background/subject/clothing/hair/skin`，区域内使用普通 grade 参数。`on_missing` 为 `report/error`，`feather` 可调整羽化，`enabled:false` 可显式关闭。
- `.cube` 只导出全局基础 grade，不包含区域、逐张曝光、颗粒、精修或雪花。

## 场景与单张覆盖

- `design.scene_plans` 必须覆盖分析中的每个场景组，逐组写 `tone/color/regions/retouch`，有人像的组另写 `portrait_geometry`；缺组或增加未知组都会失败。
- `scene_overrides.<场景组ID>`：覆盖同一场景的曝光、grade 或 retouch。
- `image_overrides.<img_ID>`：单张例外，优先级最高。
- 深度合并顺序为基础方案→场景→单张；`propose` 与 `finalize` 必须共同使用，不能只给预览做特殊效果。

## 曝光适配

`auto_exposure` 支持：

- `mode:"global"`（默认）：根据扫描原图的全局亮度中位数做有限补偿。
- `mode:"subject"`：根据当张实际人物分区计算；`target_region` 为 `subject` 或 `skin`。
- `target_median/strength/min/max`：目标、补偿比例和 EV 上下限。
- 主体区域不存在时默认失败；只有显式 `fallback:"global"` 才回退并记录。

夜景、剪影、刻意低调或高调照片应降低目标或关闭自动曝光。预览和批量都记录实际 `applied_exposure`，并检查高光剪裁，不能只看是否变亮。

## 方案差异与颜色质量

`propose` 对实际代表图渲染计算 Lab 与 RGB 差异。默认至少满足平均 DeltaE 1.8 或平均绝对 RGB 差 0.008，可在顶层 `distinctness` 调整。仅做精修强度 A/B 时可显式 `distinctness.enabled=false`。

`color_quality` 默认：

- `max_highlight_clip_increase: 8.0`（百分点）。
- `max_saturation_drop_ratio: 0.30`。

刻意低饱和、剪影、高调方案可调整阈值，但必须在设计理由中说明并让用户看预览。最终保存后还会重读文件再检查一次。

## 每套方案的对应效果图与交付锁

- `propose` 为每套方案的每张代表图生成 `proposal-previews/<方案ID>-<图片ID>.jpg`，左侧原图、右侧当前方案实际效果；每套必须覆盖全部场景组。可靠人脸区域可用时另生成 `-detail.jpg`，用相同裁切展示精修与调色局部效果。
- `方案总览.jpg` 只负责方案横向比较，不能替代逐场景组图片。联网参考图不能冒充方案实际效果图。
- `preview-manifest.json` 绑定 `analysis_digest`、方案摘要、每张效果图的场景组、尺寸和 SHA-256。批准时会重读文件、检查可读性和哈希；缺失、损坏、错组或方案改后未重渲染均失败。
- 实际把方案总览、逐场景组效果图及可用的人像局部图交付给用户后，执行：

```powershell
python scripts\photo_workflow.py deliver-previews --job "任务目录" --confirmation "已交付全部方案对应效果图与局部细节"
```

- 这个命令只记录真实交付，不会代替发送图片。未记录交付时 `approve` 拒绝；交付后图片或方案变化时 `finalize` 拒绝。修改方案并重新 `propose` 会清除旧交付记录。

## retouch 参数

- `engine:"professional"`：即使几何为 0，也执行皮肤、光影、五官、发丝、衣物与身体皮肤处理；生产 `semantic:"auto"` 固定 MediaPipe 整图 + 人脸局部分区。
- `blemish`：小面积瑕疵减弱；`smoothing/texture`：基底与原纹理；`even_tone/brightness`：肤色均匀和局部亮度。
- `dodge_burn/under_eye`：多尺度光影与眼下校正；`feature_clarity`：眼眉唇与轻微眼白去黄。
- `hair_detail/hair_finish/cloth_finish/body_skin_finish`：发丝、衣料与身体皮肤。
- `face_slim/nose_slim/eye_enlarge/body_slim`：新方案默认 0；仅用户明确需要且代表图分析允许时开启。正侧脸、大小、遮挡门控会进一步减弱或跳过。
- `normal_relight`：生产固定 0；Sapiens2 只作公开图研究。
- 专业预览与批量都执行人脸数、身份关键点、纹理、语义和变化预算门禁，失败不得静默出片。

非人像素材通常 `retouch:{}`；不得为了满足模板而对人像不可见的产品、风景或建筑套用皮肤参数。

## snow 参数（可选）

```json
"snow": {"enabled": true, "density": 1.0, "wind_angle": 14, "gust": 0.45, "face_protect": 0.6, "luma_adapt": 0.55, "skip_scene": ["indoor"]}
```

- 只在 `enabled:true` 时生效；室内外等标签来自逐张看图后的 `scene-classification.json`，存疑按不加雪。
- 人脸保护读取精修报告的 `face_boxes`。密度过高会遮盖人物，必须先预览。
- 雪花为合成效果，交付必须明示；双输出应与已确认方案共用同一 grade/retouch/auto/scene/image 覆盖，并在同一次 finalize 生成。

## 蒙版选择

`detections.json` 每个对象包括 `box/label/score/remove`，默认 `remove:false`。必须查看编号预览后才改为 true；SAM2 白色为待清理区域，红色只是可视化。任何蒙版变化都需要重新授权方案。
