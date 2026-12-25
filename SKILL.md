---
name: photo-grade-retouch
description: 对本地照片文件夹执行职业摄影师流程调色（明暗光比/白平衡/色彩色调/材质固有色分析 + 联网搜索小红书/抖音等同主题同服装热门案例追色）、背景路人杂物清除、专业自然人像精修（瑕疵匀肤保留纹理/眼白去黄/发质/衣物/光影，几何默认全0），先交付带真实前后效果图的多套方案供用户过目选择，确认后再批量输出完整EXIF成片。用户发送照片文件夹要求调色、修图、仿色追色、去路人、人像美化或精细人像精修时使用。
---

# 摄影调色与专业人像精修（严格 v2 工作流）

本技能适用于人像特写、全身/运动、亲子、婚礼、街拍、美食、宠物、室内空间、静物与多物体题材。**严禁用固定预设敷衍调色，严禁未给用户看真实效果图就批量出片，严禁把 `--self-test` / `--fixture-references` 用在用户真实照片上。**

## 路径、解释器与跨客户端工具约定（每次任务必看）

- `SKILL_DIR`：本 `SKILL.md` 所在目录的**绝对路径**（豆包工作通常在 `.../.user_skills/photo-grade-retouch`；DSH 在 `.../.dsh/skills/photo-grade-retouch`）。脚本位于 `<SKILL_DIR>/scripts/`、参考资料位于 `<SKILL_DIR>/references/`。
- **`PYTHON`（本技能专用 Python 解释器绝对路径）解析优先级**：
  1. 环境变量 `PHOTO_PYTHON`（非空且文件存在）；
  2. 外部配置 `config.json` 里的 `python_exe`（配置文件路径：`PHOTO_CONFIG` 环境变量指定；否则 Windows 为 `%LOCALAPPDATA%\PhotoGradeRetouch\config.json`，macOS/Linux 为 `~/.config/photo-grade-retouch/config.json`）；
  3. 本机其他已装齐 `requirements.txt` 依赖的 Python 3.11/3.12 环境解释器。
  **严禁直接假定裸 `python` 可用**：在豆包工作里 `python` 常解析到 `sandbox_runtime` 的 Python（缺 `cv2`/`tifffile`/`mediapipe`/`requests` 等依赖），Windows 上还可能命中商店占位 `python.exe`。
- **第一步先解析并验证 `PYTHON`**（以下整条在 PowerShell 中原样可跑，只用标准库读取配置，并用解释器自身验证依赖齐全）：
  ```powershell
  $cfg = if ($env:PHOTO_CONFIG) { $env:PHOTO_CONFIG } elseif ($env:LOCALAPPDATA) { Join-Path $env:LOCALAPPDATA 'PhotoGradeRetouch\config.json' } else { Join-Path $HOME '.config/photo-grade-retouch/config.json' }
  $py = $env:PHOTO_PYTHON
  if (-not $py -and (Test-Path -LiteralPath $cfg)) { $py = (Get-Content -LiteralPath $cfg -Raw | ConvertFrom-Json).python_exe }
  if (-not $py) { throw '未找到 PYTHON：请在外部 config.json 写入 python_exe 或设置环境变量 PHOTO_PYTHON' }
  if (-not (Test-Path -LiteralPath $py)) { throw "python_exe 不存在: $py" }
  & $py -c "import sys,numpy,cv2,PIL,tifffile,mediapipe,requests; print(sys.executable)"
  ```
  最后一行输出的路径即验证可用的 `PYTHON`。若验证报错缺依赖，按 `references/toolchain.md` 在该虚拟环境中安装 `requirements.txt`（及自动去路人所需 `requirements-ml.txt`）后重验。bash 环境用等价命令读取同一配置并做相同 `import` 验证。
- **绝不依赖跨命令保留的 shell 变量**：豆包 `PowerShell` 与 DSH `pwsh` **每次工具调用都是全新进程**，上一条命令设的 `$py`/`$PYTHON` 下一条命令里就没了。因此：**下面所有命令里的 `<PYTHON>` 与 `<SKILL_DIR>`，每次执行前都必须直接替换为真实绝对路径字面量再调用**（脚本路径一并替换为 `<SKILL_DIR>` 下的绝对路径，禁止相对 `scripts/...`）。
- **命令调用语法**：下文命令块统一按 **PowerShell** 语法给出（`& '<解释器>' '<脚本绝对路径>' ...`，路径用单引号防 `$` 展开；PowerShell 以引号字符串开头不加 `&` 会报 `ParserError`）。**在 bash/sh 环境执行时去掉每条命令开头的 `& `**（即 `'<PYTHON>' '<SKILL_DIR>/scripts/...' ...`）。
- **Windows 上禁止用 WSL 跑本技能**：必须用 Windows 原生 shell 工具（豆包 `PowerShell`、DSH `pwsh`）。不要用 WSL/Linux 工具去调用 Windows 虚拟环境的 `python.exe`、Windows 版 ExifTool 或 Windows 模型路径。
- **超时给足**：`machine-analysis`、`masks`、`propose`、`finalize` 涉及模型推理/批量精修，常需数分钟。shell 工具显式设长超时（豆包 `PowerShell` 设 `timeout: 600000`；DSH `pwsh` 设 `timeoutMs: 600000`）。若 DSH 超时转入后台 job，用 `job_output` 轮询收取到进程真正结束，**不要在旧进程仍在写 `<job>` 时并发重跑同一命令**。
- `<job>`：本次任务目录，**必须放在用户原片文件夹之外**（新建独立空目录，如 `<用户照片目录同级>/调色任务_<时间戳>` 或用户指定输出根目录下的 job 子目录；若 DSH 文件沙箱限制只能写会话工作区，则放在当前会话工作区下的独立空目录且绝不与原片目录重叠），绝不覆盖、移动、删除任何原片。运行环境与依赖详情见 `references/toolchain.md`。

### 跨客户端工具对照表（按当前实际环境选用，不要拿别家工具名硬调）
| 动作 | 豆包工作（Doubao Work） | DSH（DeepSeek Harness，桌面/Web） | 其他/通用回退 |
|---|---|---|---|
| 跑脚本命令 | `PowerShell` 工具（带 `timeout`） | `pwsh` 工具（参数 `description`+`command`+`timeoutMs`，长任务后台用 `job_output` 收取） | 当前客户端原生 shell 工具（bash 去掉开头 `& `） |
| 读文本/JSON | `Read` | `read`（参数 `file_path`；**只读 UTF-8 文本，不能读图片**） | 客户端文本读取工具 |
| 写/改 JSON | `Write` / `Edit` | `write` / `edit`（参数 `file_path` 等） | 客户端写文件工具 |
| 目检图片（原片/联系表/蒙版叠加图/预览/成片） | `Read`（直接支持 JPG/PNG） | **`read_image`（参数 `file_path`；仅支持 `.jpg/.jpeg/.png/.webp/.gif`）**。若报 `MODEL_DOES_NOT_SUPPORT_IMAGES` 或无此工具（当前所选模型非视觉模型），**必须告知用户切换到支持视觉输入的模型后再继续目检，严禁假装看过图片** | 客户端原生图片查看工具（只看 JPG/PNG 预览产物，不看 `.tif`/RAW） |
| 给用户看方案效果图（第 8 步审阅） | `<RichMediaCard>{"refs":[绝对路径,...]}</RichMediaCard>`（每卡 ≤6 图） | **不用 `RichMediaCard`**（只会输出 XML 文本）。按 DSH `present` 官方规则，审阅阶段在**回复正文消息里放图片/文件链接**：`![描述](D:/.../方案总览.jpg)`（路径分隔符用 `/`；含空格写成 `![描述](<D:/.../方案总览.jpg>)`）并同时给出可点击文件链接与 `<job>` 纯文本绝对路径 | 支持图片展示的客户端用其原生发图/附件方式；纯文本环境列出全部预览图绝对路径请用户打开过目 |
| 最终成片交付（第 10 步） | `present_files` 或正文告知文件夹绝对路径 + `<RichMediaCard>` 展示代表成片 | 用 `present` 工具交付最关键的 1–4 个文件（`files:[{path, description}]`，如代表成片/报告），**并在正文明确写出成片输出文件夹绝对路径**（`present` 本轮结束后才展示且每次最多 4 个文件，不能替代文件夹路径说明） | 正文明确告知输出文件夹绝对路径 |

## 不可跳过的执行顺序

### 1. 扫描与工具自检
```powershell
& '<PYTHON>' '<SKILL_DIR>/scripts/photo_workflow.py' doctor
& '<PYTHON>' '<SKILL_DIR>/scripts/photo_workflow.py' scan --input '<照片文件夹>' --job '<job>' --workflow-version 2
```
注意 `scan` 不加 `--self-test`（严格 v2 真实任务要求真实联网参考门禁）。
`doctor` 输出的是 JSON（退出码通常为 0，必须读 JSON 字段自行判断环境是否就绪）：
- `executable` 应等于解析出的 `PYTHON`；`packages` 中 `numpy`、`opencv-python-headless`、`pillow`、`tifffile`、`mediapipe`、`requests` 必须全部非 `null`；
- `exiftool.ready` 必须为 `true`（完整 EXIF 保留的硬依赖）；`models` 中人脸/姿态/分割等精修与分区模型必须 `ready: true`；
- 背景路人自动框选（`detect`）和大掩码修复需 `torch`/`transformers` 非 `null` 及相关模型就绪；若用户原片含 RAW（如 `.nef`/`.cr3`/`.arw`/`.dng`），还需 `darktable_cli.ready == true`（纯 JPG/PNG 素材不强求 darktable）。
以上必需项不就绪时，先按 `references/toolchain.md` 补齐再往下跑，不要带病进入 `propose`。

### 2. 生成代表图联系表并目检题材、道具与杂物
- 查看 `scan` 输出的联系表（或自行用 PIL 拼代表缩略图），用图片查看工具逐张目检代表原片（豆包 `Read` / DSH `read_image`）。
- 明确区分：**主体人物、专属道具**（如瑜伽垫、婚纱头纱、手持乐器、宠物玩具、品牌商品）与**背景路人/杂物**（路人、电线杆、垃圾桶、背景杂物）。专属道具绝不可进清理蒙版。
- 若存在背景路人/杂物需清理：
  - 需要 GroundingDINO/SAM 自动框选时（需装 `requirements-ml.txt`）：
    `& '<PYTHON>' '<SKILL_DIR>/scripts/mask_engine.py' detect --job '<job>' --queries 'person. bottle.'`（`queries` 只写要清除的目标英文小写名词，绝不写主体人物专属类别；bash 环境去掉开头 `& `，下同）。
    `& '<PYTHON>' '<SKILL_DIR>/scripts/mask_engine.py' masks --job '<job>' --expand-ratio 0.003`
  - 或用人工精修蒙版：在 `<job>/masks/` 写黑白 PNG 蒙版（255 为待清除区域），并在 `job.json` 对应 `images[i]["mask_path"]` 写入相对路径（如 `"masks/img_0003.png"`）。
  - 用图片查看工具查看 `<job>/masks/<image_id>-review.jpg`（蒙版叠加预览，JPG 格式可直接读）**确认只罩住路人与杂物、不误伤主体与专属道具**。若清理范围需调整，修改蒙版后重看预览。未实际看图通过前不得声称已复核。
  - 未挂接任何清理蒙版时 `masks_approved` 无需单独审批也可直接 `propose`；有 `mask_path` 时必须先经第 6 步 `approve` 才能 `propose`。

### 3. 机器分析（职业摄影师指标底座）
从每组选至少 1 张代表图（总共不超过 8 张，且覆盖全部题材/场景组）：
```powershell
& '<PYTHON>' '<SKILL_DIR>/scripts/design_workflow.py' machine-analysis --job '<job>' --ids img_0001,img_0002
```
检查 `<job>/analysis/machine-analysis.json`：包含亮度分布/直方图、高光阴影裁剪比例、白平衡/色温倾向、Lab/HSV 统计、`faces_detected`、`pose_detected`。人脸/姿态检测已内置**真人语义过滤**（MediaPipe 面部皮肤分区占比与椭圆长宽比过滤猫脸/毛绒玩具/暖色家具误报；人体肩宽/倾角与躯干语义过滤四足动物姿态误报）。若对检测值有异议，必须结合目检原片（豆包 `Read` / DSH `read_image`）判断并在视觉分析里写明。

### 4. 编写并封存视觉分析（明暗/光比/色彩/材质固有色 + 室内外场景标注）
详细格式见 `references/analysis-and-design.md`，写入 `<job>/analysis/visual-analysis.json`：
- 职业摄影师视角写清每个场景组的 `lighting_notes`（光位、光比、主辅光、高光/暗部层次）、`color_notes`（白平衡偏移、色彩和谐关系、材质固有色）与 `preservation_priorities`（必保的主体特征与专属道具）。
- **每组必须写 `scene`: `"indoor"`（室内/车内/棚内）或 `"outdoor"`（室外/自然光户外/半开放阳台按主体受自然天光情况判定）**——这是后续雪花“室内绝不加雪”的唯一权威依据。
- `images` 的 id 集合必须恰好等于 `machine-analysis.json` 的 `representative_ids`；每项含 `subject_review`（`subject`、`materials_colors`、`background` 非空）。
- 凡 `faces_detected > 0` 或 `pose_detected` 为真的代表图，必须额外写非空 `portrait_review`（`skin/features/hair/body_clothing/geometry` 五键）。

封存分析与方案设计逻辑：
```powershell
& '<PYTHON>' '<SKILL_DIR>/scripts/design_workflow.py' seal-analysis --job '<job>'
```
成功后状态为 `analyzed`，生成 `analysis_digest`，并**自动生成 `<job>/scene-classification.json`**（含每张图 `scene` 标签，纳入输入指纹；改场景标注会让旧预览与旧审批自动失效）。从 `<job>/job.json` 读取 `analysis_digest` 填入每套方案。

### 5. 联网检索同主题/同服装最新热门案例（必须当次真实检索）
- **当次素材必须重新搜索**：根据本次主题（如雪地大衣写真、海边瑜伽、圣诞室内亲子、美食菜品等）和服装材质去网上实时检索，**不得复用历史任务缓存的参考链接充数，严禁编造 URL、日期、点赞数或原文参数**。
- **小红书与抖音两个平台都必须尝试检索**（`queries` ≥3 条，`platforms_tried` 集合必须同时覆盖 `xiaohongshu` 与 `douyin`）。抖音或小红书网页未登录遇扫码登录墙/`web_fetch` 只返回登录页时，如实记为 `status: "blocked_login"` 并写明真实受阻现象（`notes` ≥6 字），同时补充可公开访问的真实参考。
- **按当前客户端实际具备的检索通道执行（详见 `references/trend-research.md` 第二节决策顺序）**：
  - **豆包工作**：首选已登录的豆包内置浏览器（先读 `browser-operator/SKILL.md`，用 `omni_device_use` 操作 `gcu` 打开**独立临时标签**，绝不覆盖用户正在浏览的标签）；网页搜索工具为 `general_search`。
  - **DSH / 其他 Agent**：先查看当前会话工具列表——若有可用的浏览器/Computer Use 工具（如 Playwright MCP 工具、`stagehand_*` 或官方 Computer Use 工具）则用真实存在的工具开独立页面检索；若只有 `web_search` 与 `web_fetch`（DSH 标准工具名：参数分别为 `queries` 数组、`url`），则用 `web_search` 搜小红书/抖音关键词与公开调色教程、用 `web_fetch` 读取候选 URL 正文。读不到正文的如实记 `blocked_login` 或 `page_not_publicly_accessible: true`（附 ≥8 字 `access_note`），并补充能读到真实发布日期或数字互动量的公开调色参考（如 B 站/公开摄影教程网页）。
- 具体选择器、参数提取方法和 JSON 格式严格按 `references/trend-research.md` 写入 `<job>/analysis/reference-research.json`（路径固定 `analysis/reference-research.json`，不是旧的 `references/references.json`）。
- 每条 `reference` 必须有非空 `matched_scene_groups`（引用的有效场景组 id），所有参考 `matched_scene_groups` 并集必须覆盖**全部** `scene_groups` id；`references` 总数 ≥3。

### 6. 清理蒙版审批（先于 `propose`）
复核第 2 步蒙版预览无误后执行（有蒙版时必做）：
```powershell
& '<PYTHON>' '<SKILL_DIR>/scripts/mask_engine.py' approve --job '<job>' --confirmation '已复核蒙版叠加预览：仅覆盖背景路人与杂物，主体与专属道具不在蒙版内'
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
```powershell
& '<PYTHON>' '<SKILL_DIR>/scripts/photo_workflow.py' propose --job '<job>' --schemes '<schemes.json绝对路径>'
```
成功后状态为 `awaiting_selection`，`approved` 为 `false`，产出预览（由 `propose` 原子写入并经哈希自检）：
- `<job>/方案总览.jpg`：所有方案 × 全部代表图的总览矩阵（含原图列；每格标注该图真实执行的 `清理/精修/调色` 与真实雪花状态）。
- `<job>/proposal-previews/<scheme_id>-<image_id>.jpg`：每套方案在每张代表图上的原图 vs 效果对比图（对应 `preview-manifest.json` 里 `items[i]["effect_image"]`，路径相对 `<job>`）。
- `<job>/proposal-previews/<scheme_id>-<image_id>-detail.jpg`：有人脸代表图的面部精修+调色局部前后对比（`items[i]["detail_images"]`）。
- `<job>/proposal-previews/面部统一细节对比-<image_id>.jpg`：同一面部裁剪区域上**所有方案并排**的统一对照图（`items[i]["shared_detail_overview"]`），方便横向比较精修自然度。
- `propose` 内部还会运行 CIEDE2000 与直方图**双条件区分度门禁**（AND 关系，不能靠噪点雪花凑差异）；区分度不够时报错退出，需把方案间影调/色调方向拉得更开再重跑。

`propose` 完成后，在最终批量前如需让用户看更细的精修档位 A/B，可运行 `professional_preview.py`（参数见 `references/professional-retouch.md`）。

### 8. 先交付真实效果图给用户过目（未确认绝不批量）
先用图片查看工具自己打开总览与代表图对比确认渲染正常、标签无误，然后**立即结束本轮并把选择权交给用户**。在这一轮回复里必须**真实向用户发出/展示上述效果图**（先把 `preview-manifest.json` 中的相对路径解析成 `<job>` 下的绝对路径并确认文件存在）：
1. **按当前客户端实际支持的渠道发图**：
   - **豆包工作**：用 `<RichMediaCard>{"refs":["绝对路径1","绝对路径2",...]}</RichMediaCard>` **真实发出图片**：
     - 第一张（组）：`<job>/方案总览.jpg`；
     - 按方案分组发送每套方案的代表图对比（`<job>/proposal-previews/<sid>-<iid>.jpg` 覆盖所有场景组代表图，每个 `<RichMediaCard>` 内不超过 6 张图，多组分多个相邻标签，不同方案/不同位置之间用文字说明隔开）；
     - 每个有人脸的代表图附上 `<job>/proposal-previews/面部统一细节对比-<image_id>.jpg` 或各方案 `-detail.jpg` 面部局部图。
   - **DSH（无 `RichMediaCard`）**：在回复正文消息中**逐项给出图片链接/文件链接**，让用户在客户端界面直接预览或点开查看：
     - `<job>/方案总览.jpg`（放第一条，如 `![方案总览](<D:/.../方案总览.jpg>)` + `[打开方案总览原图](<D:/.../方案总览.jpg>)`）；
     - 按方案分组列出每套方案在所有场景组代表图上的对比图 `<job>/proposal-previews/<sid>-<iid>.jpg`（Markdown 图片嵌入 + 文件链接）；
     - 每个有人脸的代表图列出 `<job>/proposal-previews/面部统一细节对比-<image_id>.jpg` 链接；
     - 末尾醒目写出**预览所在文件夹完整绝对路径**（如 `D:\...\proposal-previews\` 和 `<job>`），方便用户在文件管理器中翻看全部大图。审阅阶段**不要用 `present` 代替正文链接**（`present` 本轮结束后才展示且每次最多 4 个文件）。
   - **其他客户端**：支持图片卡片的用原生图片附件发送；纯文本终端则逐张列出上述预览图的完整绝对路径并明确提示用户打开查看。
2. 简明列出每套方案的设计意图、影调与色彩逻辑、对应的联网参考来源（标题+可点击 URL+真实点赞/日期证据；小红书/抖音若受阻如实说明未获取站内详情及补充来源）、清理范围说明、人像精修与几何处理原则（默认几何全 0）、雪花室内外策略与已知风险。
3. 明确请用户选定一套方案并给出细节反馈。**严禁在这一步自行代替用户选择，严禁直接调用 `approve` 或 `finalize`。**

### 9. 用户反馈迭代或确认后批准
- **用户提出改参数/换风格/微调精修**：修改 `schemes.json` 后重新执行第 7 步 `propose`（重跑会清空旧 `preview_delivery` 与旧审批），再次按第 8 步用当前客户端对应的方式展示新效果图并停下等用户拍板。
- **用户明确回复选定某方案**（例如“选方案一，细节保守”）：开启新一轮工具调用时，先如实登记预览交付确认（前提是上一轮确实已按第 8 步把效果图真实展示给用户），再用用户原话批准该方案：
  ```powershell
  & '<PYTHON>' '<SKILL_DIR>/scripts/photo_workflow.py' deliver-previews --job '<job>' --confirmation '<如实写明上一轮实际展示渠道与内容，例如：已在上一轮回复通过 RichMediaCard 交付方案总览、各方案全代表图对比与面部统一细节图；DSH 环境则写：已在上一轮回复正文列出方案总览及各对比图链接并提供预览目录绝对路径>'
  & '<PYTHON>' '<SKILL_DIR>/scripts/photo_workflow.py' approve --job '<job>' --scheme '<用户选定的方案ID>' --confirmation '<填入用户选择方案的原始回复内容>'
  ```
  - `approve` 门禁强制检查：已封存分析、蒙版已审批、`deliver-previews` 的 `manifest_digest`/`proposal_digest`/`reference_digest` 与当前完全一致（用户改过方案或参考后必须重新交付预览才能批准）。
  - 若用户批准主方案外还要一份户外雪花版，可用 `--snow-scheme <带雪方案ID>` 指定雪版（同样受其场景跳过策略约束）。

### 10. 批量输出成品与完整 EXIF 验收
用户批准后再执行：
```powershell
& '<PYTHON>' '<SKILL_DIR>/scripts/photo_workflow.py' finalize --job '<job>' --format jpg
```
- 默认输出到 `<job>/final/`（雪花变体到 `<job>/final-snow/`）；也可用 `--out-dir "<新子目录>"` 指定 `<job>` 内的新子目录名（不能是路径穿越或覆盖 `analysis`、`schemes`、`proposal-previews` 等内部目录，不能与输入原片目录重叠）。建议把最终交付文件夹复制或放到用户容易找到的位置时保持原文件名结构；绝不写回原片同名覆盖原文件。
- CLI 退出码：`0` 表示全部选定成片与雪花变体均成功且元数据/尺寸/方向核验通过；`2` 表示部分图片或雪花变体失败（stdout JSON 含 `ok:false`、`status:"completed_with_errors"` 与 `failed_items` 明细，`job.json` 对应记录标 `final_error`，此时可用 `--resume` 修完参数后重跑）；`1` 表示流程/门禁异常中断（如未审批直接调用）。Python 函数 `finalize()` 本身返回 `report` 字典而不因单张失败抛异常，按 `report["errors"]` 判断。
- `finalize` 内部对每张成片调用 `metadata_engine.preserve_metadata` 并核验：
  - 源图存在的 EXIF/MakerNotes/GPS/IPTC/ICC 标签全部保留（ExifTool `-TagsFromFile ... -all:all#` 直拷原始有理数/数值，杜绝非标准快门 APEX 有理数十进制往返舍入偏移；非标准 XMP 镜像若与同名 EXIF 逐值一致，记为 `preserved_via_exif_equivalent` 豁免并如实报告）；
  - 源图本来就没有的字段**绝不伪造**，在报告中如实列出；
  - 成片像素宽高与图像一致，`Orientation = 1`（旋转已在像素层面归正）；
  - 像素级完整性检查（`EXIF` 写入用 `metadata_engine` 的 ExifTool 环境调用，切勿裸调 exe 导致缺 `exiftool_files` 报错）。
- 检查 `<job>/final-report.json` 无 `errors`（同时核对 CLI 退出码为 `0`），用图片查看工具抽查 1–3 张代表成片（豆包 `Read` / DSH `read_image` 打开 `final/` 下的 `.jpg` 成片，确认画质自然、肤色真实、路人已除、室内无雪）。然后按当前客户端交付：**豆包工作**用 `present_files`（文档/报告类）或在正文告知用户输出文件夹绝对路径，并用 `<RichMediaCard>` 展示代表性成片（一次成片交付不要对同一批图重复发多个卡片渠道）；**DSH** 用 `present` 交付最关键的 1–4 个文件并在正文醒目写出**完整成片输出文件夹绝对路径**（`final/` 与 `final-snow/` 的绝对路径）。所有成片保留完整 EXIF（源无字段除外，如实说明）。

## 辅助自测（仅开发/审计用，绝不用于用户正式出片）
（同样把 `<PYTHON>` 与 `<SKILL_DIR>` 替换为绝对路径；bash 环境去掉开头 `& `）
- 离线无权重门禁单测（可在精简 CI 跑）：`& '<PYTHON>' '<SKILL_DIR>/scripts/unit_self_test.py'`
- 严格 v2 设计流程自测：`& '<PYTHON>' '<SKILL_DIR>/scripts/design_self_test.py' --out '<新空目录>'`（内部自动使用公开测试图与 `self_test` 标记，不代表真实联网检索）
- 专业精修参数与几何边界自测：`& '<PYTHON>' '<SKILL_DIR>/scripts/professional_self_test.py' --out '<新空目录>'`
