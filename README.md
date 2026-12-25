# photo-grade-retouch

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue.svg)
[![CI](https://github.com/meihuaanying/photo-grade-retouch/actions/workflows/ci.yml/badge.svg)](https://github.com/meihuaanying/photo-grade-retouch/actions/workflows/ci.yml)

面向本地照片文件夹的**摄影调色 + 专业自然人像精修 + 背景路人杂物清除** Agent 技能（兼容**豆包工作 / Doubao Work**、**DSH（DeepSeek Harness）**，以及遵循 `SKILL.md` 规范的 Claude Code / Codex 等本地 AI Agent）。

它不是套预设滤镜，也不靠一键 AI 换脸，而是把一整套可校验的工作流固化为**代码级硬门禁**：

1. **职业摄影师流程分析与封存**：先分析原片明暗分布、光比光位、高光/暗部溢出、白平衡色温、色彩关系与材质固有色，结合语义分割/人脸/姿态机器指标写入 `visual-analysis.json` 并执行 `seal-analysis` 封存摘要。
2. **真实联网参考追色**：必须针对**本次**题材和服装实时检索小红书、抖音等平台的同主题热门调色案例，记录真实 URL、原文参数与日期/数字互动证据。`analysis/reference-research.json` 与方案 `reference_ids` 通过代码门禁绑定（`propose` 强校验，造假 ID、缺参考、未覆盖全部场景组均拒绝执行）。检索通道自动适配客户端：豆包优先已登录内置浏览器；DSH 优先可用的浏览器/Computer Use 工具，无浏览器时回退 `web_search` + `web_fetch`。小红书/抖音未登录遇登录墙时如实记为 `blocked_login` 或 `page_not_publicly_accessible`，并补充可公开读取全文的摄影案例，绝不编造链接、参数或点赞数。
3. **去背景路人不伤专属道具**：支持 GroundingDINO + SAM2.1 文本框选蒙版或人工精细蒙版，经叠加预览人工复核、`mask_engine.py approve` 审批后（必须先于 `propose`），由 Big-LaMa 仅对蒙版内像素做修复补全，蒙版外像素保持不变。
4. **专业自然人像精修（默认几何全 0）**：基于 MediaPipe 语义分区，在**原图像素**上做局部瑕疵淡化、分频匀肤保留皮肤纹理、肤色均匀、眼白去黄（不发蓝）、五官微清晰、发丝与发质、衣物褶皱光影整理、颈面肤色衔接与双曲线光影修饰。**`face_slim`/`nose_slim`/`eye_enlarge`/`body_slim` 默认全部 `0`**，除非用户明确要求否则绝不动脸型身形。内置真人语义过滤，防止把猫毛、暖色家具误判成脸去磨皮。
5. **先给真实效果图，用户拍板后才批量**：
   - 2–4 套真实差异化的调色方案（`grade` 非 grain-only 有效调色门禁 + CIEDE2000 与直方图距离 AND 联合区分度门禁 + 三项色彩质量门禁）；
   - 每套方案自动渲染**当前照片真实执行流水线**的前后效果图：总览矩阵 `方案总览.jpg`、每张代表图对比图、人像面部局部对比与全方案统一面部细节对照；
   - Agent 必须按宿主客户端能力把效果图真实展示给用户（豆包工作用 `<RichMediaCard>`；DSH 在消息正文给出预览图 Markdown 链接并提供任务目录路径；其他客户端用原生图片附件）→ 用户选择或反馈调整（改参重出效果图）→ 确认后 `deliver-previews` + `approve` → 才允许 `finalize` 批量。`approve` 会强校验预览已交付声明、`manifest_digest` 与方案/参考哈希一致，杜绝跳过用户确认或批准后偷改参数。
6. **完整 EXIF 与方向核验**：通过 ExifTool 回写（`-all:all#` 直拷原始有理数，避免非标准快门速度等 APEX 有理数格式化往返偏移）并逐项核对源图 EXIF、MakerNotes（机身镜头私有信息）、GPS、IPTC、ICC Profile。源有字段不丢失（与同名 EXIF 逐值一致的非标准 XMP 镜像记为 `preserved_via_exif_equivalent` 并如实报告）；源无字段绝不伪造、如实说明；像素宽高与 `Orientation=1` 强核验。
7. **跨题材泛化与室内禁雪**：支持面部/全身人像、运动、美食、宠物、室内空间、静物多物体等题材；场景组 `scene: "indoor"/"outdoor"` 在 `seal-analysis` 时自动生成 `scene-classification.json` 驱动雪花分流——室内与未分类场景强制跳过雪花，绝不在室内飘雪。

## 目录结构

```
photo-grade-retouch/
├── SKILL.md                    # Agent 执行规范（入口）
├── LICENSE                     # MIT License（仅覆盖本仓库代码与文档）
├── NOTICE.md                   # 第三方模型权重许可与商用注意事项
├── requirements.txt            # 核心 Python 依赖（CI/离线单测亦使用）
├── requirements-ml.txt         # 可选重 ML 依赖（torch/torchvision/transformers，用于自动路人框选与Big-LaMa修复）
├── references/                 # 调色理论、检索方法、方案JSON、精修边界、分析与EXIF、工具链详解
├── scripts/                    # 全部执行脚本（CLI 与门禁实现）
└── .github/workflows/ci.yml    # GitHub Actions 离线单测 CI
```

## 安装与配置

### 1. 放置技能目录
把整个仓库 clone 到你的 Agent 技能目录下（**仓库根目录即技能目录**，因为 `SKILL.md` 在根目录）：
- **豆包工作（Doubao Work）**：放到个人技能目录 `.../.doubao/agent_mode/workspace/.user_skills/photo-grade-retouch`（即 `~/.doubao/...` 对应的 `.user_skills/photo-grade-retouch`），或按客户端“导入本地技能”功能指向仓库目录。
- **DSH（DeepSeek Harness）**：放到用户技能目录 **`~/.dsh/skills/photo-grade-retouch`**（Windows 即 `%USERPROFILE%\.dsh\skills\photo-grade-retouch\SKILL.md`）。也可放到项目根目录的 `.dsh/skills/photo-grade-retouch`（项目级优先级更高）。
  - 注意：如果你的 DSH 安装了 `@michengai/dsh-skills-manager` 插件且在其 `skills-manager/state.json` 里把 `sources.agents` 关成了 `false`，放在 `~/.agents/skills` 下的技能可能不会被该管理器启用；放在 **`~/.dsh/skills`** 下最稳妥（DSH 核心默认扫描 `user-dsh` 根目录）。
  - 目录与 frontmatter 要求：目录名必须是 kebab-case（`photo-grade-retouch` 符合），frontmatter 含 `name: photo-grade-retouch` 与 `description` 即可；在 DSH 新开会话里模型可通过 `skill` 工具加载，也可在斜杠菜单里直接调用。
- **其他兼容 `SKILL.md` 的 Agent**（如 Claude Code、Codex 等）：放入对应的 skills 目录（例如 `~/.claude/skills/photo-grade-retouch` 或 `~/.agents/skills/photo-grade-retouch`）。

```bash
git clone https://github.com/meihuaanying/photo-grade-retouch.git photo-grade-retouch
cd photo-grade-retouch
```

### 2. 安装 Python 依赖
推荐 Python 3.11 或 3.12（Windows / macOS / Linux 均可）：

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# 核心依赖（调色、MediaPipe 精修、元数据、离线单测，不需要 PyTorch）
pip install -r requirements.txt

# 可选：背景路人自动检测框选（GroundingDINO/SAM2.1）与 Big-LaMa 路人修复推理
# 有 NVIDIA 显卡建议先从 https://pytorch.org 安装对应 CUDA 版本的 torch/torchvision
pip install torch torchvision
pip install -r requirements-ml.txt
```

### 3. 安装外部命令行工具
- **ExifTool（必需，用于完整 EXIF 写入与核验）**
  - Windows：从 <https://exiftool.org/> 下载官方 Windows 包解压，得到 `exiftool.exe` 与同目录 `exiftool_files` 文件夹（两者必须放在一起）。放到 PATH，或在配置文件里写 `exiftool` 绝对路径。
  - macOS：`brew install exiftool`
  - Ubuntu / Debian：`sudo apt-get install libimage-exiftool-perl`
- **darktable（处理 RAW 如 `.nef`/`.cr3`/`.arw` 时需要）**
  - 官网 <https://www.darktable.org/> 下载安装；脚本用 `darktable-cli --disable-opencl --apply-custom-presets false` 解码 RAW 为基准 TIFF。仅处理 JPG/PNG 时可不装 darktable。

### 4. 下载模型权重（下载到仓库之外的本地目录，不进入 Git）
默认下载根目录为 `~/.photo-grade-retouch/models`（可通过 `PHOTO_TOOL_HOME` 环境变量或外部配置文件 `tool_home` 指定到其他盘/目录）：

```bash
# 只下人像精修与语义分割必需的 MediaPipe 模型（体积小、无需 torch 即可跑精修）
python scripts/prepare_models.py --target mediapipe

# 下载全套：MediaPipe + Big-LaMa 修复权重 + GroundingDINO/SAM2.1 检测分割权重
python scripts/prepare_models.py --target all

# 校验模型文件完整性与哈希
python scripts/prepare_models.py --target verify
```

### 5. 外部配置文件（可选）
所有路径优先级为：**环境变量 > 外部 JSON 配置 > 系统默认**。
配置文件放在仓库之外：
- Windows：`%LOCALAPPDATA%\PhotoGradeRetouch\config.json`
- Linux/macOS：`~/.config/photo-grade-retouch/config.json`
- 或用环境变量 `PHOTO_CONFIG` 指定任意路径。

示例（按自己的安装位置填写，不需要的键删掉）：
```json
{
  "tool_home": "D:\\PhotoTools\\pgr",
  "python_exe": "D:\\PhotoTools\\pgr\\.venv\\Scripts\\python.exe",
  "exiftool": "D:\\PhotoTools\\exiftool\\exiftool.exe",
  "darktable_cli": "C:\\Program Files\\darktable\\bin\\darktable-cli.exe"
}
```

支持的常用环境变量：
- `PHOTO_TOOL_HOME`：模型/缓存根目录；
- `PHOTO_EXIFTOOL`（或 `EXIFTOOL`）：ExifTool 可执行文件路径；
- `PHOTO_DARKTABLE`（或 `DARKTABLE_CLI`）：`darktable-cli` 路径；
- `PHOTO_PYTHON`：运行本技能脚本使用的 Python 解释器绝对路径（`SKILL.md` 规定 Agent 按 `PHOTO_PYTHON` → `config.json` 的 `python_exe` → 已验证装好依赖的解释器顺序解析 `PYTHON`，**不会盲用 PATH 里缺依赖的裸 `python`**）；
- `PHOTO_COMFYUI_ROOT`（或 `COMFYUI_ROOT`）：可选 ComfyUI 根目录；
- `PHOTO_PHOTOSHOP` / `PHOTO_LIGHTROOM`：可选 Photoshop / Lightroom 路径（本技能核心自动流程不依赖它们）；
- `HF_ENDPOINT`：Hugging Face 下载源端点（官方不可达时 `prepare_models.py` 会自动回退公开镜像站）。

详细配置项与商业工具/模型边界说明见 `references/toolchain.md`。

**多 Agent 共用一份环境**：因为 `config.json`、`python_exe` 虚拟环境、ExifTool 与 `tool_home` 模型权重都在技能目录**之外**，同一台电脑上同时给豆包工作（`.user_skills`）和 DSH（`.dsh/skills`）各装一份技能时，两边会自动共用同一个 Python 环境、同一个 `config.json` 和同一份模型权重，**不会重复下载数 GB 模型**（注意：若某些技能安装位置按默认 PATH 解析裸 `python` 到豆包沙箱 Python 会缺依赖，本技能 `SKILL.md` 已专门规避）。

## 怎么用（对 Agent 说一句话即可）

把你想处理的照片文件夹路径发给 Agent，例如：

> 用 photo-grade-retouch 帮我处理这个文件夹里的照片：`D:\Photos\2026-圣诞写真`。我想要胶片清透感人像、去背景路人、保留皮肤质感不要网红脸，给我几套带效果图的方案我选一下，成片保留完整 EXIF。

Agent 会按 `SKILL.md` 严格执行：
1. `doctor` + `scan`（在原片目录之外新建任务目录 `<job>`，原片只读不动）；
2. 识别并复核路人/杂物蒙版（保护瑜伽垫、婚纱、乐器等专属道具），跑 `machine-analysis`；
3. 目检代表图，编写包含光比/色温/材质固有色与室内外场景标签 `scene` 的 `visual-analysis.json`，`seal-analysis` 封存；
4. **当次实时联网检索**小红书/抖音同主题同服装热门案例并写入 `analysis/reference-research.json`（抖音未登录受阻如实记录）；审批清理蒙版；
5. 设计 2–4 套差异化方案并 `propose` 渲染真实效果图；
6. **先把方案总览、各方案全代表图前后对比和统一面部局部对比图发给用户**，附带每套方案的摄影逻辑与参考链接，停下等用户选择；
7. 用户选定后执行 `deliver-previews` → `approve --confirmation "<用户原话>"` → `finalize`，并输出 EXIF 核验报告与成片路径。

### 常用 CLI（供高级用户手动调用或排错）
把 `<PYTHON>` 替换为你的技能 Python 解释器**绝对路径**（如 `config.json` 的 `python_exe`），`<SKILL_DIR>` 替换为技能目录**绝对路径**，每次命令里直接写绝对路径（不要依赖跨终端会话保留的变量或当前目录下的相对 `scripts/`）：

```powershell
# PowerShell 写法（注意保留开头的调用运算符 &）：
& '<PYTHON>' '<SKILL_DIR>/scripts/photo_workflow.py' doctor

& '<PYTHON>' '<SKILL_DIR>/scripts/photo_workflow.py' scan --input '<原片文件夹>' --job '<外部新任务目录>' --workflow-version 2

& '<PYTHON>' '<SKILL_DIR>/scripts/mask_engine.py' detect --job '<job>' --queries 'person. bottle.'
& '<PYTHON>' '<SKILL_DIR>/scripts/mask_engine.py' masks --job '<job>' --expand-ratio 0.003
# 人工复核 <job>/masks/<id>-review.jpg 后（approve 需放在 propose 前）：
& '<PYTHON>' '<SKILL_DIR>/scripts/mask_engine.py' approve --job '<job>' --confirmation '已确认蒙版仅覆盖路人杂物'

& '<PYTHON>' '<SKILL_DIR>/scripts/design_workflow.py' machine-analysis --job '<job>' --ids img_0001,img_0005
# 写好 <job>/analysis/visual-analysis.json 后封存：
& '<PYTHON>' '<SKILL_DIR>/scripts/design_workflow.py' seal-analysis --job '<job>'
# 联网检索后写好 <job>/analysis/reference-research.json：
& '<PYTHON>' '<SKILL_DIR>/scripts/photo_workflow.py' propose --job '<job>' --schemes '<schemes.json绝对路径>'

# 把生成的效果图发给用户过目后，得到用户明确选择再执行：
& '<PYTHON>' '<SKILL_DIR>/scripts/photo_workflow.py' deliver-previews --job '<job>' --confirmation '<如实说明已向用户展示效果图的渠道>'
& '<PYTHON>' '<SKILL_DIR>/scripts/photo_workflow.py' approve --job '<job>' --scheme s1_natural_restore --confirmation '<用户选定方案的回复原文>'
& '<PYTHON>' '<SKILL_DIR>/scripts/photo_workflow.py' finalize --job '<job>' --format jpg
```

> bash / sh / macOS / Linux 环境：去掉每条命令开头的 `& `（即 `'<PYTHON>' '<SKILL_DIR>/scripts/...' ...`），其余参数不变。

## 宿主客户端差异适配（豆包工作 vs DSH）

`SKILL.md` 已内置跨客户端工具对照表，解决两个宿主工具名与行为差异导致“技能装了却调不动”的问题：

| 环节 | 豆包工作（Doubao Work） | DSH（DeepSeek Harness） |
|---|---|---|
| 执行命令 | `PowerShell`（设 `timeout: 600000`） | `pwsh`（`description`+`command`+`timeoutMs: 600000`；后台任务用 `job_output` 收取；**禁用 WSL 工具跑 Windows Python**） |
| 目检图片 | `Read` | `read_image`（参数 `file_path`，仅收 jpg/png/webp/gif；若当前模型不支持图像输入报 `MODEL_DOES_NOT_SUPPORT_IMAGES`，会提示用户切换到 `supportsImages: true` 的视觉模型，绝不假装目检） |
| 方案过目（第 8 步） | `<RichMediaCard>` 发送总览/各方案对比/面部统一细节图 | 不用 `RichMediaCard`；在回复正文给出预览图的 Markdown 图片/文件链接 + `<job>` 与 `proposal-previews` 绝对路径，停下等用户确认 |
| 批准登记（第 9 步） | `deliver-previews` 的 `--confirmation` 如实描述已通过 RichMediaCard 发送 | `deliver-previews` 的 `--confirmation` 如实描述已在正文给出预览链接及路径 |
| 最终交付（第 10 步） | `present_files` / 正文告知路径 + `<RichMediaCard>` 代表成片 | `present` 交付 1–4 个代表文件 + 正文醒目给出 `final/`（及 `final-snow/`）完整文件夹绝对路径 |
| 联网检索（第 5 步） | 已登录豆包内置浏览器（`browser-operator` + `omni_device_use` 独立临时标签）或 `general_search` | 有可用的浏览器/MCP/Computer Use 工具则用真实存在的工具；否则用 `web_search`（`queries` 数组）+ `web_fetch`（`url`）尝试小红书/抖音并如实记 `blocked_login`，补充可公开读取全文的调色案例 |

`finalize` CLI 退出码约定：`0` = 所有选定成片与雪花变体成功；`2` = 部分图片/雪花变体失败（stdout JSON 含 `ok:false`、`failed_items` 具体原因，可用 `--resume` 断点续跑修复）；`1` = 流程或门禁异常中断。

## 测试与 CI

- **离线门禁与算法单测（无需 GPU、PyTorch、模型权重或 darktable；只需 `requirements.txt` 和 ExifTool）**：
  ```bash
  & '<PYTHON>' '<SKILL_DIR>/scripts/unit_self_test.py'
  ```
  覆盖 13 组测试：CIEDE2000 标准向量与 AND 区分度规则、EXIF 方向 1–8 映射与 16-bit TIFF 元数据核验、精修几何默认 0 与参数/许可门禁、眼白去黄不发蓝、雪花密度单调与室内/未知场景跳过及封存自动生成 `scene-classification.json`、路径与方案 ID 安全校验、方案设计非占位与调色有效性门禁、联网参考门禁（新鲜度、小红书+抖音尝试、真实 URL 与平台匹配、证据诚实性、场景覆盖、`fixture_references` 锁定）、`scan` 路径安全与配置环境变量覆盖、视觉分析一致性门禁、人脸椭圆与姿态几何过滤门禁。GitHub Actions 在 Ubuntu + Python 3.11/3.12 上自动运行该测试。
- **完整严格 v2 流程自测（内部标记 `--self-test`，使用公开测试图和 fixture 参考走通门禁测试，不代表真实联网检索）**：
  ```bash
  & '<PYTHON>' '<SKILL_DIR>/scripts/design_self_test.py' --out '<新空测试目录>'
  & '<PYTHON>' '<SKILL_DIR>/scripts/professional_self_test.py' --out '<新空测试目录>'
  ```
  这些自测只用于开发验证，**严禁**把 `--self-test` 或 `--fixture-references` 用于用户真实出片。

## 许可证与模型权重说明（重要）

- **本仓库源码与文档**以 **MIT License** 开源（见 `LICENSE`）。
- **第三方模型权重不包含在本仓库中**，由 `prepare_models.py` 按需从上游下载，各自受其上游许可证约束：
  - MediaPipe 模型、GroundingDINO：Apache-2.0；
  - SAM 2.1：遵循 Meta 对应模型仓库的许可证条款；
  - Big-LaMa：LaMa 代码 Apache-2.0，但预训练权重使用 Places2 数据集训练，**Places2 数据集许可偏向非商业科研用途——商业客片交付前请自行核实许可或替换为已取得商用授权的模型**；
  - Sapiens2 仅限外部研究实验且生产门禁默认禁用，不在本仓库分发。
- 详见 `NOTICE.md`。

## 已知限制（诚实说明）

- **小红书/抖音网页未登录限制**：未登录访问抖音搜索通常会遇到扫码登录弹窗，小红书匿名 `web_fetch` 详情页也可能只返回登录页。技能要求如实记录 `blocked_login` / `page_not_publicly_accessible`，并用已登录浏览器可见的真实详情页或**可公开访问全文的摄影案例（如 B 站、公开摄影教程网页）**满足参考门禁，绝不伪造链接、参数或点赞数。若你希望拿到更多小红书/抖音站内原文参数，请先在你 Agent 使用的浏览器里登录对应平台再发起任务。
- **精细复杂遮挡的路人移除**：多人重叠、路人紧贴主体轮廓或大面积前景遮挡时，Big-LaMa 纯像素修复仍可能产生局部纹理涂抹感，需要先精修蒙版（收窄膨胀）或在 Photoshop 等工具中人工局部修补后再入库核验。
- **极特殊光影与浓妆**：默认几何全 0 和保守强度是为了“像本人、不假脸”。如果你明确想要更明显的轮廓修饰，需要在确认预览时明确告诉 Agent 开启对应几何幅度并肉眼确认效果图。
