---
name: photo-grade-retouch
description: 对本地照片文件夹执行职业摄影师流程调色（明暗光比/白平衡/色彩色调/材质固有色分析 + 联网搜索小红书/抖音等同主题同服装热门案例追色）、背景路人杂物清除、专业自然人像精修（瑕疵匀肤保留纹理/眼白去黄/发质/衣物/光影，几何默认全0），先交付带真实前后效果图的多套方案供用户过目选择，确认后再批量输出完整EXIF成片。用户发送照片文件夹要求调色、修图、仿色追色、去路人、人像美化或精细人像精修时使用。
---

# 摄影调色与专业人像精修（严格 v2 工作流）

本技能适用于人像特写、全身/运动、亲子、婚礼、街拍、美食、宠物、室内空间、静物与多物体题材。**严禁用固定预设敷衍调色，严禁未给用户看真实效果图就批量出片，严禁把 `--self-test` / `--fixture-references` 用在用户真实照片上。**

## 路径与运行变量约定
- `SKILL_DIR`：本 `SKILL.md` 所在目录的绝对路径（脚本在 `SKILL_DIR/scripts/`）。
- `PYTHON`：Python 解释器路径，优先级为环境变量 `PHOTO_PYTHON` → 外部配置 `config.json` 的 `python_exe` → 当前已装好依赖的 `python`。切勿在脚本或文档里写死任何个人盘符路径。
- `<job>`：本次任务目录，**必须放在用户原片文件夹之外**（新建独立空目录，如 `<用户照片目录同级>/调色任务_<时间戳>` 或用户指定输出根目录下的 job 子目录），绝不覆盖、移动、删除任何原片。
- 运行环境配置与依赖安装详见 `references/toolchain.md`；首次使用若缺模型或 ExifTool，先运行 `doctor` 与 `prepare_models.py` 按提示补齐。

## 不可跳过的执行顺序

### 1. 扫描与工具自检
```bash
python scripts/photo_workflow.py doctor
python scripts/photo_workflow.py scan --input "<照片文件夹>" --job "<job>" --workflow-version 2
```
注意 `scan` 不加 `--self-test`（严格 v2 真实任务要求真实联网参考门禁）。

### 2. 生成代表图联系表并目检题材、道具与杂物
- 查看 `scan` 输出的联系表（或自行用 PIL 拼代表缩略图），用 Read 逐张目检代表原片。
- 明确区分：**主体人物、专属道具**（如瑜伽垫、婚纱头纱、手持乐器、宠物玩具、品牌商品）与**背景路人/杂物**（路人、电线杆、垃圾桶、背景杂物）。专属道具绝不可进清理蒙版。
- 若存在背景路人/杂物需清理：
  - 需要 GroundingDINO/SAM 自动框选时（需装 `requirements-ml.txt`）：
    `python scripts/mask_engine.py detect --job "<job>" --queries "person. bottle."`（`queries` 只写要清除的目标英文小写名词，绝不写主体人物专属类别）。
    `python scripts/mask_engine.py masks --job "<job>" --expand-ratio 0.003`
  - 或用人工精修蒙版：在 `<job>/masks/` 写黑白 PNG 蒙版（255 为待清除区域），并在 `job.json` 对应 `images[i]["mask_path"]` 写入相对路径（如 `"masks/img_0003.png"`）。
  - 用 Read 查看 `<job>/masks/<image_id>-review.jpg`（蒙版叠加预览）**确认只罩住路人与杂物、不误伤主体与专属道具**。若清理范围需调整，修改蒙版后重看预览。
  - 未挂接任何清理蒙版时 `masks_approved` 无需单独审批也可直接 `propose`；有 `mask_path` 时必须先经第 6 步 `approve` 才能 `propose`。

### 3. 机器分析（职业摄影师指标底座）
从每组选至少 1 张代表图（总共不超过 8 张，且覆盖全部题材/场景组）：
```bash
python scripts/design_workflow.py machine-analysis --job "<job>" --ids img_0001,img_0002
```
检查 `<job>/analysis/machine-analysis.json`：包含亮度分布/直方图、高光阴影裁剪比例、白平衡/色温倾向、Lab/HSV 统计、`faces_detected`、`pose_detected`。人脸/姿态检测已内置**真人语义过滤**（MediaPipe 面部皮肤分区占比与椭圆长宽比过滤猫脸/毛绒玩具/暖色家具误报；人体肩宽/倾角与躯干语义过滤四足动物姿态误报）。若对检测值有异议，必须结合 Read 目检原片判断并在视觉分析里写明。

### 4. 编写并封存视觉分析（明暗/光比/色彩/材质固有色 + 室内外场景标注）
详细格式见 `references/analysis-and-design.md`，写入 `<job>/analysis/visual-analysis.json`：
- 职业摄影师视角写清每个场景组的 `lighting_notes`（光位、光比、主辅光、高光/暗部层次）、`color_notes`（白平衡偏移、色彩和谐关系、材质固有色）与 `preservation_priorities`（必保的主体特征与专属道具）。
- **每组必须写 `scene`: `"indoor"`（室内/车内/棚内）或 `"outdoor"`（室外/自然光户外/半开放阳台按主体受自然天光情况判定）**——这是后续雪花“室内绝不加雪”的唯一权威依据。
- `images` 的 id 集合必须恰好等于 `machine-analysis.json` 的 `representative_ids`；每项含 `subject_review`（`subject`、`materials_colors`、`background` 非空）。
- 凡 `faces_detected > 0` 或 `pose_detected` 为真的代表图，必须额外写非空 `portrait_review`（`skin/features/hair/body_clothing/geometry` 五键）。

封存分析与方案设计逻辑：
```bash
python scripts/design_workflow.py seal-analysis --job "<job>"
```
成功后状态为 `analyzed`，生成 `analysis_digest`，并**自动生成 `<job>/scene-classification.json`**（含每张图 `scene` 标签，纳入输入指纹；改场景标注会让旧预览与旧审批自动失效）。从 `<job>/job.json` 读取 `analysis_digest` 填入每套方案。

### 5. 联网检索同主题/同服装最新热门案例（必须当次真实检索）
- **当次素材必须重新搜索**：根据本次主题（如雪地大衣写真、海边瑜伽、圣诞室内亲子、美食菜品等）和服装材质去网上实时检索，**不得复用历史任务缓存的参考链接充数，严禁编造 URL、日期、点赞数或原文参数**。
- **小红书与抖音两个平台都必须尝试检索**（`queries` ≥3 条，平台记录覆盖 `xiaohongshu` 与 `douyin`）。抖音网页未登录遇扫码登录墙时如实记为 `status: "blocked_login"` 并写明真实弹窗现象（≥6 字），同时补充可公开访问的真实参考；也可用已登录的内置浏览器（`browser-operator`）检索小红书获取真实详情页参数与点赞数。
- 具体选择器、参数提取方法和 JSON 格式严格按 `references/trend-research.md` 写入 `<job>/analysis/reference-research.json`（路径固定 `analysis/reference-research.json`，不是旧的 `references/references.json`）。
- 每条 `reference` 必须有非空 `matched_scene_groups`（引用的有效场景组 id），所有参考 `matched_scene_groups` 并集必须覆盖**全部** `scene_groups` id；`references` 总数 ≥3。

### 6. 清理蒙版审批（先于 `propose`）
复核第 2 步蒙版预览无误后执行（有蒙版时必做）：
```bash
python scripts/mask_engine.py approve --job "<job>" --confirmation "已复核蒙版叠加预览：仅覆盖背景路人与杂物，主体与专属道具不在蒙版内"
```
未审批蒙版直接 `propose` 会被门禁拒绝（报 `Cleanup masks have not been approved`）。

### 7. 设计 2–4 套差异化方案并渲染预览
- 严格按 `references/scheme-format.md` 与 `references/color-theory.md` 编写 `schemes.json`（2–4 套，`id` 用 `^[A-Za-z0-9_-]+$` 1–64 位 ASCII）。
- **每套方案都要**：
  - `analysis_digest` 等于封存值；`reference_ids` 非空且为已验证参考 id 的子集。
  - `grade`（或按组 `scene_overrides` 合并后的 `grade`）包含**真实明暗/色彩调整**，不能只加 `grain`（`grade_has_effective_adjustment` 门禁）。
  - `design` 完整写明职业摄影师推理：`intent`、`reference_basis`（引用具体参考作者的参数与思路如何映射到本次原片明暗/材质）、`risks`、含 `blacks/midtones/highlights/subject_background` 的 `tone_plan`、含 `white_balance/key_colors/saturation/harmony` 的 `color_plan`、含 `skin_or_subject/clothing_or_material/background` 的 `region_plan`、`portrait_plan`（`skin/features/hair/body/geometry`）、`scene_plans`（键恰好为全部场景组 id；有真人或姿态组另写非空 `portrait_geometry`）。各项文字具体，禁写“默认/无/常规/TODO”等占位词。
  - **人像精修几何默认全部 0**：`face_slim`、`nose_slim`、`eye_enlarge`、`body_slim` 全部为 `0`（含 `0.0`），`normal_relight: 0`、`identity_guard: 1.0`；只有用户在本次对话中明确要求瘦脸/大眼/瘦身时才按用户明确要求小幅度开启，并如实展示在面部细节效果图里。精修参数只用 `retouch_engine.PRO_RANGES` 中的键（见 `references/professional-retouch.md`）。
  - **非人像场景组（纯美食/宠物/空间/物件，且机器分析无 face/pose）**：`scene_overrides` 对 `retouch` 采用 `deep_merge`（深合并），所以只写 `"retouch": {}` 会**原样继承**顶层精修参数而不是清空！必须在 `scene_overrides["<组id>"]["retouch"]` 显式写入**全强度为 0 的参数对象**（见 `references/scheme-format.md` 的 `NON_PERSON_RETUCH_OFF` 模板，`texture: 1.0`、`identity_guard: 1.0`、其余强度/亮度/几何全 `0`），才能做到像素零改动（`retouch_applied=False`、标签不误标精修），并用组级 `grade` 做材质专属调色（非人主体时 `skin/subject` 区域蒙版为空、不要指望 `skin` 分区给猫或汉堡加效果）。
  - **雪花规则**：默认不加雪花。仅当用户明确要求雪花/冬日氛围时，在方案或场景组设 `"snow": {"enabled": true, "density": 0.15~0.45, "skip_scene": ["indoor"]}`。引擎强制按封存 `scene` 跳过室内及未分类场景（宁可漏加绝不室内飘雪）。

运行（不加 `--fixture-references`）：
```bash
python scripts/photo_workflow.py propose --job "<job>" --schemes "<schemes.json>"
```
成功后状态为 `awaiting_selection`，`approved` 为 `false`，产出预览（由 `propose` 原子写入并经哈希自检）：
- `<job>/方案总览.jpg`：所有方案 × 全部代表图的总览矩阵（含原图列；每格标注该图真实执行的 `清理/精修/调色` 与真实雪花状态）。
- `<job>/proposal-previews/<scheme_id>-<image_id>.jpg`：每套方案在每张代表图上的原图 vs 效果对比图（对应 `preview-manifest.json` 里 `items[i]["effect_image"]`，路径相对 `<job>`）。
- `<job>/proposal-previews/<scheme_id>-<image_id>-detail.jpg`：有人脸代表图的面部精修+调色局部前后对比（`items[i]["detail_images"]`）。
- `<job>/proposal-previews/面部统一细节对比-<image_id>.jpg`：同一面部裁剪区域上**所有方案并排**的统一对照图（`items[i]["shared_detail_overview"]`），方便横向比较精修自然度。
- `propose` 内部还会运行 CIEDE2000 与直方图**双条件区分度门禁**（AND 关系，不能靠噪点雪花凑差异）；区分度不够时报错退出，需把方案间影调/色调方向拉得更开再重跑。

`propose` 完成后，在最终批量前如需让用户看更细的精修档位 A/B，可运行 `professional_preview.py`（参数见 `references/professional-retouch.md`）。

### 8. 先交付真实效果图给用户过目（未确认绝不批量）
**立即结束本轮并把选择权交给用户**，在这一轮回复里必须：
1. 用 `<RichMediaCard>{"refs":["绝对路径1","绝对路径2",...]}</RichMediaCard>` **真实发出图片**（把 `preview-manifest.json` 与上面的相对路径解析成 `<job>` 下的绝对路径，确认文件存在）：
   - 第一张（组）：`<job>/方案总览.jpg`；
   - 按方案分组发送每套方案的代表图对比（`<job>/proposal-previews/<sid>-<iid>.jpg` 覆盖所有场景组代表图，每个 `<RichMediaCard>` 内不超过 6 张图，多组分多个标签）；
   - 每个有人脸的代表图附上 `<job>/proposal-previews/面部统一细节对比-<image_id>.jpg` 或各方案 `-detail.jpg` 面部局部图。
2. 简明列出每套方案的设计意图、影调与色彩逻辑、对应的联网参考来源（标题+可点击 URL+真实点赞/日期证据；抖音受阻则如实说明未获取抖音公开数据）、清理范围说明、人像精修与几何处理原则（默认几何全 0）、雪花室内外策略与已知风险。
3. 明确请用户选定一套方案并给出细节反馈。**严禁在这一步自行代替用户选择，严禁直接调用 `approve` 或 `finalize`。**

### 9. 用户反馈迭代或确认后批准
- **用户提出改参数/换风格/微调精修**：修改 `schemes.json` 后重新执行第 7 步 `propose`（重跑会清空旧 `preview_delivery` 与旧审批），再次按第 8 步发送新 RichMediaCard 效果图并停下等用户拍板。
- **用户明确回复选定某方案**（例如“选方案一，细节保守”）：开启新一轮工具调用时，先如实登记预览交付确认（前提是上一轮确实已把上述效果图发给用户），再用用户原话批准该方案：
  ```bash
  python scripts/photo_workflow.py deliver-previews --job "<job>" --confirmation "已在上一轮回复通过 RichMediaCard 向用户交付方案总览、各方案全代表图对比与面部统一细节图"
  python scripts/photo_workflow.py approve --job "<job>" --scheme "<用户选定的方案ID>" --confirmation "<填入用户选择方案的原始回复内容>"
  ```
  - `approve` 门禁强制检查：已封存分析、蒙版已审批、`deliver-previews` 的 `manifest_digest`/`proposal_digest`/`reference_digest` 与当前完全一致（用户改过方案或参考后必须重新交付预览才能批准）。
  - 若用户批准主方案外还要一份户外雪花版，可用 `--snow-scheme <带雪方案ID>` 指定雪版（同样受其场景跳过策略约束）。

### 10. 批量输出成品与完整 EXIF 验收
用户批准后再执行：
```bash
python scripts/photo_workflow.py finalize --job "<job>" --format jpg
```
- 默认输出到 `<job>/final/`（雪花变体到 `<job>/final-snow/`）；也可用 `--out-dir "<新子目录>"` 指定 `<job>` 内的新子目录名（不能是路径穿越或覆盖 `analysis`、`schemes`、`proposal-previews` 等内部目录，不能与输入原片目录重叠）。建议把最终交付文件夹复制或放到用户容易找到的位置时保持原文件名结构；绝不写回原片同名覆盖原文件。
- CLI 退出码：`0` 表示全部选定成片与雪花变体均成功且元数据/尺寸/方向核验通过；`2` 表示部分图片或雪花变体失败（stdout JSON 含 `ok:false`、`status:"completed_with_errors"` 与 `failed_items` 明细，`job.json` 对应记录标 `final_error`，此时可用 `--resume` 修完参数后重跑）；`1` 表示流程/门禁异常中断（如未审批直接调用）。Python 函数 `finalize()` 本身返回 `report` 字典而不因单张失败抛异常，按 `report["errors"]` 判断。
- `finalize` 内部对每张成片调用 `metadata_engine.preserve_metadata` 并核验：
  - 源图存在的 EXIF/MakerNotes/GPS/IPTC/ICC 标签全部保留（ExifTool `-TagsFromFile ... -all:all#` 直拷原始有理数/数值，杜绝非标准快门 APEX 有理数十进制往返舍入偏移；非标准 XMP 镜像若与同名 EXIF 逐值一致，记为 `preserved_via_exif_equivalent` 豁免并如实报告）；
  - 源图本来就没有的字段**绝不伪造**，在报告中如实列出；
  - 成片像素宽高与图像一致，`Orientation = 1`（旋转已在像素层面归正）；
  - 像素级完整性检查（`EXIF` 写入用 `metadata_engine` 的 ExifTool 环境调用，切勿裸调 exe 导致缺 `exiftool_files` 报错）。
- 检查 `<job>/final-report.json` 无 `errors`，抽查成片（Read 打开 1–3 张代表成片确认画质自然、肤色真实、路人已除、室内无雪），然后用 `present_files` 或在正文中告知用户输出文件夹绝对路径，并用 `<RichMediaCard>` 展示代表性成片或前后对比（一次成片交付不要重复发多个卡片渠道）。所有成片保留完整 EXIF（源无字段除外，如实说明）。

## 辅助自测（仅开发/审计用，绝不用于用户正式出片）
- 离线无权重门禁单测（可在精简 CI 跑）：`python scripts/unit_self_test.py`
- 严格 v2 设计流程自测：`python scripts/design_self_test.py --out "<新空目录>"`（内部自动使用公开测试图与 `self_test` 标记，不代表真实联网检索）
- 专业精修参数与几何边界自测：`python scripts/professional_self_test.py --out "<新空目录>"`
