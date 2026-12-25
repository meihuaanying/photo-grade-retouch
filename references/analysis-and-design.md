# 通用摄影分析与封存流程（v2）

适用题材：人像特写/半身、全身/运动写真、婚纱旅拍、亲子家庭、宠物萌宠、美食菜品、室内空间/家居、建筑街景、多物体静物与产品拼贴等。**绝不预设“只有人像”**。

## 一、代表图选取规则
- 从 `<job>/job.json` 中 `status == "ready"` 的图片里挑选代表图：
  - 总数不超过 **8** 张；
  - 每个你准备划分的 `scene_group` **至少要有 1 张代表图**（否则 `propose` 预览无法覆盖该组）。
- 代表图应当能代表一组里共同的光位/色温/题材属性；同组内若有严重曝光差异常片，可通过方案 `image_overrides` 单独微调，或在划分 `scene_groups` 时按光位不同拆成两组。

## 二、`machine-analysis` 产出与真人语义过滤
运行：
```powershell
& '<PYTHON>' '<SKILL_DIR>/scripts/design_workflow.py' machine-analysis --job '<job>' --ids img_0001,img_0003,img_0005
```
（`<PYTHON>` 为 `SKILL.md` 解析验证过的解释器绝对路径，`<SKILL_DIR>` 为技能目录绝对路径；PowerShell 必须带开头 `& `，bash 环境去掉 `& `。）
生成 `<job>/analysis/machine-analysis.json`：
- `representative_ids`：参与机器分析的代表图 id 列表；
- `images` 每项包含：
  - 明暗指标：亮度均值/中位数/分位点、直方图分布、高光与阴影裁剪比例等；
  - 色彩指标：RGB/Lab/HSV 均值与分散度、白平衡偏移倾向、饱和度分布等；
  - `faces_detected`（整数，检出的真人脸数）与 `pose_detected`（布尔，是否检出可信人体姿态）。
- **为什么猫和客厅检出数变成 0 是正确行为**：通用面部关键点模型和人体姿态模型在猫脸、毛绒玩具、暖色木家具、四足动物上容易产生假阳性。`retouch_engine` 现已统一用面部椭圆几何 + MediaPipe 面部皮肤分区语义占比（阈值 0.35）+ 人体肩宽比/躯干倾角/躯干语义三重过滤。过滤后：
  - 只有 `faces_detected > 0` 或 `pose_detected` 为真的图，代码才强制要求你写 `portrait_review` 和 `scene_plans` 的 `portrait_geometry`；
  - 如果你肉眼确认图里确实有真人，但机器因严重遮挡/极小远景没检出来：你依然可以在 `visual-analysis.json` 对应条目主动加上 `portrait_review`，并在 `scene_plans` 加 `portrait_geometry`（此时 `group_has_person` 会按有人组处理）。

## 三、`visual-analysis.json` 完整结构

写入 `<job>/analysis/visual-analysis.json`（UTF-8 JSON 对象）：

```json
{
  "status": "complete",
  "task_type": "海边运动写真与室内人像混合批次（自行按实际填写具体题材描述）",
  "material_summary": "非空字符串：概述本批涉及的皮肤、棉麻/羊毛/皮革/金属/织物、食物、毛发、木石等主要材质及其固有色特征",
  "scene_groups": [
    {
      "id": "g_portrait_indoor",
      "member_ids": ["img_0005"],
      "scene": "indoor",
      "visual_summary": "非空：这组画面拍的是什么、构图与主体位置",
      "lighting_notes": "非空：光源类型、光位方向、光质软硬、光比与高光/暗部问题",
      "color_notes": "非空：色温冷暖、偏色倾向、主辅色关系与关键材质固有色",
      "preservation_priorities": ["非空字符串数组：必须保住的特征，如肤质纹理/标志性痣/特定服装色/瑜伽垫道具"]
    },
    {
      "id": "g_beach_outdoor",
      "member_ids": ["img_0001"],
      "scene": "outdoor",
      "visual_summary": "晴天海滩全身运动人像",
      "lighting_notes": "强日光侧上方硬光，沙滩反光强",
      "color_notes": "天空青蓝、沙滩亮黄白、小麦色皮肤",
      "preservation_priorities": ["肢体舒展比例", "瑜伽垫完整"]
    }
  ],
  "images": [
    {
      "id": "img_0005",
      "scene_group": "g_portrait_indoor",
      "visual_observations": "非空：该代表图的具体视觉观察（人物姿态、服装、道具、背景元素、需清理的杂物）",
      "lighting_notes": "非空：该图具体受光情况（可与组级互补写更细）",
      "color_notes": "非空：该图具体色彩情况",
      "confidence": "high",
      "subject_review": {
        "subject": "非空：画面主体是什么",
        "materials_colors": "非空：主体材质与固有色（如暖橙肤色、深藏青羊毛西装、白衬衫）",
        "background": "非空：背景内容、亮度与干扰元素（如红幕布、左侧路人）"
      },
      "portrait_review": {
        "skin": "非空：皮肤状态观察（瑕疵、油光、暗沉、泛红、纹理状况）",
        "features": "非空：五官神态观察（眼神、眼白黄度、牙齿、唇部、鼻翼光影；仅写美化观察不改五官结构）",
        "hair": "非空：发质发型观察（毛躁、贴头皮、发丝光泽、发色）",
        "body_clothing": "非空：体态与服装观察（姿态舒展度、衣物褶皱、肩颈线条）",
        "geometry": "非空：几何边界说明（如：身份特征明确，保持脸型下颌五官几何全 0）"
      }
    },
    {
      "id": "img_0001",
      "scene_group": "g_beach_outdoor",
      "visual_observations": "海滩瑜伽全身男性，左后方沙滩有站立路人需清除",
      "lighting_notes": "强侧顶日光，肢体阴影边缘清晰，沙滩高反光",
      "color_notes": "蓝天青蓝饱和高，沙滩亮白微黄，黑黄运动服对比强",
      "confidence": "high",
      "subject_review": {
        "subject": "做瑜伽的男性与瑜伽垫",
        "materials_colors": "小麦色皮肤、黑黄速干运动服、深蓝瑜伽垫",
        "background": "蓝天碧海浅沙滩及远处路人"
      },
      "portrait_review": {
        "skin": "全身景别面部很小，皮肤做轻度匀肤保留健康小麦光泽",
        "features": "景别原因五官像素小，仅做自然清晰度不液化",
        "hair": "短发自然轮廓",
        "body_clothing": "运动服速干质感保留，瑜伽垫边缘不受变形影响",
        "geometry": "全身动作比例锁定，四肢与肩腰几何全 0"
      }
    }
  ]
}
```

### 硬性校验点（`validate_visual_analysis`）
- `status` 必须为 `"complete"`；`task_type`、`material_summary` 为非空非占位字符串。
- 所有 `scene_groups[*].member_ids` 拼起来**恰好无重叠、无遗漏**地覆盖 `job["images"]` 中 `status == "ready"` 的全部图片 id！
- 每组 `id`、`visual_summary`、`lighting_notes`、`color_notes` 非空，`preservation_priorities` 为非空字符串列表。
- 可选 `scene`（或组内 `environment` 字段）取值合法：
  - `normalize_scene_label` 支持 `"indoor"`（别名 `"室内"`, `"屋内"`, `"车内"`, `"棚内"` 等归一为 `indoor`）与 `"outdoor"`（别名 `"outdoors"`, `"室外"`, `"户外"`, `"外景"` 等归一为 `outdoor`）；非法字符串直接抛 `ValueError`。
  - **强烈建议每个组都显式写 `"scene": "indoor"` 或 `"outdoor"`**：不写时默认为 `"unknown"`，而雪花策略对 `unknown` 会按室内安全策略跳过（避免室内误加雪），因此户外想加雪的图片一定要准确标成 `"outdoor"`。
- `images` 列表的 `id` 集合**必须恰好等于** `machine-analysis.json` 的 `representative_ids`（不多不少）。每项 `scene_group` 必须属于该图在 `scene_groups` 中所属的组 id。
- 每项 `confidence` 非空（常用 `"high"` / `"medium"`），`subject_review` 中 `subject`、`materials_colors`、`background` 三键都非空。
- 若该代表图在 `machine-analysis` 中 `faces_detected > 0` 或 `pose_detected` 为真，必须提供完整非空 `portrait_review`（`skin/features/hair/body_clothing/geometry` 五键缺一不可）。

## 四、`seal-analysis` 封存做了什么

```powershell
& '<PYTHON>' '<SKILL_DIR>/scripts/design_workflow.py' seal-analysis --job '<job>'
```
1. 重新运行 `validate_visual_analysis` 校验视觉分析与机器分析的一致性。
2. 计算并写入 `job["analysis_digest"]`（绑定 `machine-analysis.json` + `visual-analysis.json` 的内容哈希）。
3. 根据 `visual-analysis.json` 的组级 `scene`（或 `environment`）与单图可选 `scene` 覆盖生成场景映射 `visual_scene_map(visual)`，**自动写入 `<job>/scene-classification.json`**：
   - 结构包含 `analysis_digest` 与 `images` 字典（`{"img_0001": {"scene": "outdoor"}, ...}`）；
   - 同时把 `record["scene"]` 写到 `job["images"]` 对应记录中并保存 `job.json`。
4. 把 `job["status"]` 设为 `"analyzed"`。

封存后若再想改 `visual-analysis.json` 或 `scene` 标签：直接改文件再跑一次 `seal-analysis` 即可生成新的 `analysis_digest` 和场景文件；旧 `proposals` / `preview-manifest` 因 `analysis_digest` 或 `base_inputs` 指纹变化会自动失效，必须重新 `propose` 并给用户看新效果图。
（`photo_workflow.load_scene_map` 还做了兼容回退：若老任务没有 `scene-classification.json`，会尝试从 `analysis/visual-analysis.json` 实时计算场景映射；新任务无需手动创建该文件，交给 `seal-analysis` 自动生成最可靠。）

## 五、跨题材泛化设计要点

| 题材 | 影调色彩关注点 | 精修/清理/雪花边界 |
|---|---|---|
| 面部特写/半身肖像 | 皮肤血色（橙/红 HSL 轻调）、眼白中性灰、唇色自然、背景色不抢脸 | `retouch` 低强度多参数协同；几何全 0；眼白去黄不发蓝；保留痣与细纹；可正常加雪但避开面部五官（雪花引擎自带人脸避让） |
| 全身/运动/旅拍 | 环境光比、天空高光、肢体立体度与服装质感；大场景保持空间层次 | `pose_detected` 触发 `portrait_review` 与 `portrait_geometry`；禁几何拉伸四肢；保护瑜伽垫/滑板/球拍等专属道具不进路人蒙版 |
| 宠物（猫狗等） | 毛色固有色（金棕/纯白不偏蓝）、眼神光清亮、毛发质感锐度、背景互补色 | 人脸/姿态过滤防止猫被当人磨皮；组级 `retouch` 零强度或 `{}`；通过 `grade` 全局与 `hsl`（如压黄毛）调色 |
| 美食餐饮 | 暖调食欲感、中调亮度、油光高光控制、红色肉类/番茄不溢出、蔬菜翠绿 | 非人组关闭人像精修保护芝麻脆皮纹理；用 `grade` 全局与 `hsl` 调食物固有色，不用 `regions.skin` |
| 室内空间/家居/建筑 | 窗内外光比（压窗光提室内暗部）、混合色温（窗外冷+室内暖）、透视横平竖直观感 | 室内 `scene: "indoor"` 强制禁雪；关人像精修；保留木纹/布艺/墙面材质；清理无关路人但不抹掉固定家具装饰 |
| 多物体/产品/拼贴 | 各物件中性色准、金属反光质感、统一色温但不抹平固有色 | 关人像精修；用全局 `grade` 统一色温与对比；蒙版清理仅限明确要去的背景杂物 |

## 六、EXIF 与元数据完整保留标准（`metadata_engine.preserve_metadata`）

每轮交付前对每张成片自动执行（也可单独调用核验）：
1. **保留源字段**：通过 ExifTool 把源文件的 EXIF、MakerNotes（厂商私有信息，尼康 NEF/JPEG 镜头与机身参数）、GPS、IPTC、ICC Profile 写回输出成片。
2. **非标准 XMP 镜像等效豁免**：某些中间工具会在 XMP 中生成与标准 EXIF 值完全一致的镜像标签（如 `xmp:exposuretime` 文本格式与 EXIF 数值标签命名不同），若逐值核对确认对应 EXIF 已存在且一致，将其列入 `preserved_via_exif_equivalent` 视为已保留而不误报丢失，同时在报告中如实展示数量与明细。
3. **源无字段绝不编造**：源图本身没有的 EXIF 字段（例如部分公开图无 GPS 或序列号）保持为空，并在报告的未填/缺失项中如实呈现；绝不把其他照片的拍摄参数伪造进去。
4. **方向与像素尺寸**：像素在读取阶段已按 EXIF `Orientation`（1–8 全映射与 `ImageOps.exif_transpose` 像素级一致，单测覆盖）转正，输出 `Orientation` 强制规范为 `1`，并核验 `actual_pixel_dimensions` 与实际输出像素宽高一致（`pixel_dimensions_ok` 与 `orientation_ok` 均为 true，`preserve_metadata` 返回 `ok: True` 才算通过）。
5. **PNG/TIF/JPG 格式**：用户日常验收默认 `--format jpg`（画质参数高质量），需要无损中间结果或 16-bit 时可传 `--format tif`（元数据同样由 `preserve_metadata` 写入与校验）。
