# photo-grade-retouch

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

面向本地照片文件夹的摄影调色与专业人像精修 Skill。核心不是套用固定预设，而是强制执行：

**实际看图与场景分析 → 逐场景方案设计 → 每套方案对应效果图 → 用户选择与反馈 → 确认后批量 → 全量画质及 EXIF 核验。**

## 核心能力

- 按题材、主体、光线、明暗、白平衡、固有色和背景关系设计调色，而不是只按风格名套 LUT。
- 支持背景、主体、皮肤、头发和衣物分区调色，以及主体/肤色曝光和肤色保护。
- 使用 MediaPipe 整图与人脸局部分区进行保守人像精修，覆盖瑕疵、纹理、光影、五官、发丝和衣料。
- 路人和杂物仅在检测框、蒙版与清除范围经用户确认后处理。
- 新任务几何调整默认关闭，身份、纹理、语义和变化预算门禁失败时停止交付。
- 最终重读核验尺寸、方向、EXIF、GPS、MakerNotes 和 ICC；源文件没有的字段如实报告。

## 方案选择必须附对应效果图

每套调色/精修方案都会真实渲染当前代表图，并生成：

- `方案总览.jpg`：用于方案横向比较。
- `proposal-previews/<方案ID>-<图片ID>.jpg`：当前方案的原图/效果图前后对比，每套覆盖每个场景组。
- `proposal-previews/<方案ID>-<图片ID>-detail.jpg`：有可靠人脸区域时，以相同裁切展示局部细节。
- `preview-manifest.json`：记录方案摘要、场景覆盖、图片尺寸和 SHA-256。

**网络参考图不能代替当前方案的实际效果图，只发本地路径或文字说明也不算交付。** Agent 必须先把对应图片实际展示给用户，再运行 `deliver-previews` 记录交付。未完成交付、图片损坏、场景缺失或方案变更时，`approve` / `finalize` 会锁定。

## 环境与安装

主要验证环境为 Windows + Python 3.12；其他系统尚未完整验收。

```powershell
git clone https://github.com/meihuaanying/photo-grade-retouch.git
cd photo-grade-retouch
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

另需：

- [ExifTool](https://exiftool.org/)：最终元数据继承与核验。
- [darktable](https://www.darktable.org/)：仅处理 RAW 时需要。
- 可选：PyTorch、Transformers、Grounding DINO、SAM2、Big-LaMa，用于检测、蒙版和路人/杂物清除。
- 可选：ComfyUI，用于经过单独验收的局部生成式补全，不是默认依赖。

将本目录作为完整 Skill 文件夹放入 Agent 的 Skills 目录，确保 `SKILL.md` 位于本仓库根目录。

### 配置路径

```powershell
$env:PHOTO_TOOL_HOME = "D:\PhotoTools"
$env:EXIFTOOL = "D:\PhotoTools\exiftool\exiftool.exe"
$env:DARKTABLE_CLI = "D:\PhotoTools\darktable\bin\darktable-cli.exe"
python scripts\photo_workflow.py doctor
python scripts\prepare_models.py --target mediapipe
```

更多配置和第三方边界见 [`references/toolchain.md`](references/toolchain.md)。

## 工作流入口

```powershell
# 1. 扫描；新任务默认 v2 严格流程
python scripts\photo_workflow.py scan --input "照片文件夹" --job "照片文件夹\豆包修图输出\新任务"

# 2. 机器分析；实际看图后编写 visual-analysis.json 并封存
python scripts\design_workflow.py machine-analysis --job "任务目录" --ids img_0001,img_0008
python scripts\design_workflow.py seal-analysis --job "任务目录"

# 3. 根据分析设计方案并真实渲染对应效果图
python scripts\photo_workflow.py propose --job "任务目录" --schemes "方案.json"

# 4. Agent 实际展示全部对应图片后，记录交付并由用户选择
python scripts\photo_workflow.py deliver-previews --job "任务目录" --confirmation "已交付全部方案对应效果图与可用局部细节"
python scripts\photo_workflow.py approve --job "任务目录" --scheme natural --confirmation "用户明确选择与反馈"

# 5. 批量与逐张质检
python scripts\photo_workflow.py finalize --job "任务目录" --format jpg
```

完整参数及视觉分析格式见 [`SKILL.md`](SKILL.md)、[`references/analysis-and-design.md`](references/analysis-and-design.md) 和 [`references/scheme-format.md`](references/scheme-format.md)。

## 回归测试

```powershell
python scripts\design_self_test.py --out "新的测试目录" --portrait "你有权使用的公开测试人像.png"
python scripts\professional_self_test.py --input "公开测试人像.png" --out "新的专业回归目录"
python scripts\self_test.py --output "基础兼容测试目录"
```

测试不附带私人照片或模型权重。合成题材和公开小图只能验证功能与门禁，不能替代每种新真实题材的代表图预览与美学验收。

## 隐私与许可

- 原始照片只读，任务输出写入单独子目录。
- 真实照片默认不发送到云端；联网参考检索只使用文字化题材、服装和风格特征。
- 仓库不包含用户照片、测试成片、模型权重、访问令牌或商业软件。
- 本仓库原创代码与文档采用 [MIT License](LICENSE)。
- 第三方工具、模型、商标和参考内容仍遵循各自许可证；MIT 不重新许可这些内容。Sapiens2 仅用于公开图研究，真实照片生产禁用。
