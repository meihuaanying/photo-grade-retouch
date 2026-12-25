# 运行工具链、外部依赖与模型安装

本技能的核心流水线是确定性的本地算法（色彩/精修/语义分割/修复/元数据），不依赖云端 API 额度，也不强制需要 Photoshop 或像素蛋糕 GUI 才能工作。所有路径通过**环境变量或仓库外的 JSON 配置文件**解析，开源代码内不含任何个人绝对路径。

## 一、运行路径解析（`runtime_config.py`）

优先级：**环境变量 > 外部 JSON 配置文件 > 系统默认路径 / PATH 查找**。

外部配置文件位置（**永远在仓库/技能目录之外，绝不提交进 Git**）。因为配置文件与 `tool_home` 模型权重都放在技能目录之外，**豆包工作与 DSH 各自加载同名技能时会自动共用同一份外部配置、同一个虚拟环境和同一套模型权重，不会重复下载数 GB 模型**：
- 环境变量 `PHOTO_CONFIG` 指定路径；
- Windows 默认：`%LOCALAPPDATA%\PhotoGradeRetouch\config.json`；
- macOS / Linux 默认：`~/.config/photo-grade-retouch/config.json`。

配置文件示例（按需填写，不需要的项可省略）：
```json
{
  "tool_home": "/path/to/photo-tool-home",
  "python_exe": "/path/to/python",
  "darktable_cli": "/usr/bin/darktable-cli",
  "exiftool": "/usr/bin/exiftool",
  "comfyui_root": "/path/to/ComfyUI",
  "photoshop_exe": "/Applications/Adobe Photoshop 2025/Adobe Photoshop 2025.app/Contents/MacOS/Adobe Photoshop",
  "lightroom_exe": "/path/to/Lightroom"
}
```

常用环境变量与默认值：
| 用途 | 环境变量 | config.json 键 | 默认/查找规则 |
|---|---|---|---|
| 配置入口 | `PHOTO_CONFIG` | — | 见上方 OS 默认路径 |
| 工具与模型根目录 `TOOL_HOME` | `PHOTO_TOOL_HOME` | `tool_home` | `~/.photo-grade-retouch`（模型在 `TOOL_HOME/models`，MediaPipe 模型在 `TOOL_HOME/models/mediapipe`） |
| 本技能 Python | `PHOTO_PYTHON` | `python_exe` | `sys.executable`（指启动脚本的那个解释器本身——若误用 PATH 里的豆包沙箱 `python` 启动，就指向缺依赖的沙箱环境；因此务必先按 `SKILL.md` 从 `PHOTO_PYTHON`/`config.json` 解析并用依赖 import 实测验证 `PYTHON`） |
| ExifTool | `PHOTO_EXIFTOOL` 或 `EXIFTOOL` | `exiftool` | PATH 中的 `exiftool`；Windows `C:\Program Files\ExifTool\exiftool.exe`；`TOOL_HOME/exiftool/exiftool.exe` 等 |
| darktable CLI | `PHOTO_DARKTABLE` 或 `DARKTABLE_CLI` | `darktable_cli` | PATH 中 `darktable-cli`；Windows `C:\Program Files\darktable\bin\darktable-cli.exe`；macOS `/opt/homebrew/bin/darktable-cli` 等 |
| ComfyUI 目录 | `PHOTO_COMFYUI_ROOT` 或 `COMFYUI_ROOT` | `comfyui_root` | `TOOL_HOME/ComfyUI` |
| Photoshop | `PHOTO_PHOTOSHOP` 或 `PHOTOSHOP_EXE` | `photoshop_exe` | Windows 自动搜 `C:\Program Files\Adobe\Adobe Photoshop*` |
| Lightroom Classic | `PHOTO_LIGHTROOM` 或 `LIGHTROOM_EXE` | `lightroom_exe` | Windows 自动搜 `C:\Program Files\Adobe\Adobe Lightroom Classic*` |
| HuggingFace 镜像端点 | `HF_ENDPOINT` | — | 默认 `https://huggingface.co`；下载器官方源失败会自动尝试 `https://hf-mirror.com` 镜像 |

## 二、安装顺序（新机器开箱）

1. **Python 版本**：推荐 Python 3.11 或 3.12（MediaPipe Tasks、NumPy 2、OpenCV、PyTorch 均有成熟轮子）。
2. **核心依赖（无 PyTorch 也可调色/精修/EXIF/跑离线单测）**：
   **必须用 `<PYTHON>` 自身的 `-m pip` 安装**，严禁裸敲 `pip install`（否则容易装进 PATH 里第一个 Python，如豆包沙箱 Python，导致真正运行时仍 `ModuleNotFoundError`）：
   ```powershell
   & '<PYTHON>' -m pip install -r '<SKILL_DIR>/requirements.txt'
   ```
   包含 `numpy`、`opencv-python-headless`、`Pillow`、`tifffile`、`mediapipe`、`requests`、`psutil`。安装后用 `SKILL.md` 里的 `& $py -c "import numpy,cv2,PIL,tifffile,mediapipe,requests"` 实测验证（bash 环境去掉 `& ` 直接用引号路径调用）。
3. **RAW 解码（处理 NEF/CR3/ARW 等相机原片需要）**：安装 [darktable](https://www.darktable.org/)（免费开源）。
   - 本技能用 `darktable-cli` 将 RAW 解码为中间 TIFF，传入参数包含 `--disable-opencl` 与 `--apply-custom-presets false`，避免 OpenCL 驱动崩溃与 darktable 自动套用用户本地风格预设污染色彩基准。
4. **完整 EXIF 保留（必须）**：安装 [ExifTool](https://exiftool.org/)。
   - Ubuntu/Debian：`sudo apt-get install libimage-exiftool-perl`；macOS：`brew install exiftool`；Windows 可解压官方 `exiftool-xx.zip` 包。
   - **Windows 重要提示**：官方 Windows 包中 `exiftool.exe` 依赖同目录下的 `exiftool_files`（含 `perl532.dll` 等），**不要从其他工作目录直接用 shell 裸调 `exiftool.exe` 绝对路径**，务必通过本技能的 `metadata_engine`（其 `run_exiftool` / `_exiftool_env` 会把 exe 所在目录和 `exiftool_files` 加入 `PATH` 并清理 `PERL5LIB` 后调用）来运行。
5. **模型权重下载**（下载到 `TOOL_HOME/models` 下，带官方 pin 版本与 SHA256/MD5 校验，下载工具在 `download_utils.py`，清单在 `model_manifest.py`）：
   ```powershell
   & '<PYTHON>' '<SKILL_DIR>/scripts/prepare_models.py' --target mediapipe
   & '<PYTHON>' '<SKILL_DIR>/scripts/prepare_models.py' --target all
   & '<PYTHON>' '<SKILL_DIR>/scripts/prepare_models.py' --target verify
   ```
   - `--target mediapipe`：只下载 MediaPipe 模型（体积小，~25MB，够做人像精修、人脸/姿态与自拍多类语义分割、区域调色）。
   - `--target all`（默认）：下载 MediaPipe + Big-LaMa 修复模型 + GroundingDINO/SAM2.1 检测分割权重（后两者较大，约数 GB）。
6. **重 ML 依赖（只有用 GroundingDINO/SAM 自动检测路人框、Big-LaMa 大模型修复或 HuggingFace 模型时才需要）**：
   ```powershell
   # 先按显卡情况安装合适 PyTorch（CUDA 版从 pytorch.org 官方 index-url 装）；始终用 <PYTHON> -m pip
   & '<PYTHON>' -m pip install torch torchvision
   & '<PYTHON>' -m pip install -r '<SKILL_DIR>/requirements-ml.txt'
   ```
   若机器未装 torch 或仅有 CPU 小显存：
   - 背景路人清理仍可用**人工/Agent 绘制的精确蒙版 PNG**（写入 `job.json` 的 `mask_path`），`lama_engine` 使用 Big-LaMa 需要 torch（`lama_engine.py` 在 torch 可用时执行 `big-lama.pt` 推理）。
   - 也可用本机已装的 ComfyUI（若配置 `comfyui_root`）作为扩展推理环境，但以当前 `lama_engine` / `mask_engine` 实际代码路径为准；先用 `& '<PYTHON>' '<SKILL_DIR>/scripts/photo_workflow.py' doctor` 检查实际可用组件。

## 三、本机可选商业工具与开源模型的定位（能力边界透明）

- **MediaPipe（Apache-2.0）**：`face_landmarker.task`（478 点人脸关键点）、`pose_landmarker_lite.task`（人体姿态）、`selfie_multiclass_256x256.tflite`（自拍多类：背景/头发/身体皮肤/五官/衣物等）、`hair_segmenter.tflite`（头发精细分割）。负责提供**语义分区蒙版**，所有皮肤、眼白、头发、衣物像素运算都作用在原图真实像素上，不生成假脸。
- **Big-LaMa（`big-lama.pt`，约 205MB）**：成熟的大掩码图像修复模型，擅长背景路人移除后的墙面/沙滩/植被/地面连续纹理补全。模型权重基于 LaMa（Sanster 开源分发包）；注意 LaMa 训练数据 Places2 的原始许可声明偏研究/非商业场景，**商业客片交付前请自行评估许可或获取商业授权**（详见 `NOTICE.md`）。
- **GroundingDINO (`IDEA-Research/grounding-dino-tiny`, Apache-2.0) + SAM2.1 (`facebook/sam2.1-hiera-base-plus`, Meta SAM2 许可)**：用于 `mask_engine.py detect` 根据文字提示定位背景路人/瓶子/电线杆等候选框并精细分割成蒙版。自动框选结果**必须经过人眼查看 `masks/<id>-review.jpg` 确认**，不能直接无审查喂给清理。
- **Sapiens2（Meta 研究许可）**：仅允许研究/评估实验（`allow_restricted_research` 内部研究开关，且**严格 v2 生产任务的 JSON 配置里禁止写 `allow_restricted_research` 或任何 `_` 开头的内部键**，写了直接报错）。默认精修不使用 Sapiens2，只用许可清晰的 MediaPipe。
- **Photoshop / Lightroom Classic**：用户若已购买安装，可通过配置路径在特定环节调用（如 Photoshop 手动精修个别高难穿帮、Lightroom Classic 人工精调），但**不是本技能默认自动流水线的硬依赖**，也不应为了绕门禁把任务甩给不可控 GUI 自动化后声称走了本流程。
- **像素蛋糕 / 冰淇淋 AI 等商业 AI 修图软件**：
  - 它们的优势是整脸/五官/发丝神经修饰能力强；但普遍需要会员授权、GUI 交互或专有积分，且很多“一键导出”会重压缩丢失 MakerNotes/GPS 等 EXIF，直接导出也容易改变人物五官身份特征。
  - 在本技能中的正确角色：可作为用户本机已有的**辅助对比参考**或用户明确指定时的补充工具；本技能自身固化的“专业精修引擎”采用**原图像素上的分区光影/纹理/色彩处理**，满足默认几何全 0、EXIF 完整保留、可批量可复现的要求。
  - 若用户明确要求把某几张交像素蛋糕精修，也必须先征得其确认，并在修完后用 `metadata_engine.preserve_metadata` 把原始 EXIF 回写并逐项校验，不能丢掉相机原始信息。

## 四、常见自检命令
（PowerShell 语法如下；bash 环境去掉开头 `& `；`<PYTHON>`、`<SKILL_DIR>` 每次替换为绝对路径）
- 环境与依赖检查：`& '<PYTHON>' '<SKILL_DIR>/scripts/photo_workflow.py' doctor`
- 离线单元测试（CI 可跑，不需要 torch 和模型文件）：`& '<PYTHON>' '<SKILL_DIR>/scripts/unit_self_test.py'`

## 五、宿主客户端常见问题（豆包工作 / DSH）
- **文件沙箱拒绝写入（如 DSH 报 `[sandbox: file access denied under ... mode]`）**：这是宿主 Agent 自身的文件访问策略，不是本技能代码故障。把 `<job>` 放到当前会话允许写入的工作区目录下（仍须与原片目录不重叠），或按宿主客户端正常权限流程请用户授权访问对应目录；**不要用混淆路径、转义或换编码等方式绕过沙箱**。
- **非视觉模型不能看图**：DSH 的 `read_image` 每次调用都会校验当前会话模型路由的 `inputModalities` 是否含 `image`，否则抛 `ImageInputError`（`MODEL_DOES_NOT_SUPPORT_IMAGES`）。出现该错误时请用户在 DSH 中切换到带视觉能力的模型（模型配置里 `supportsImages: true` 或声明支持 `image` 输入模态）再继续。`read_image` 仅支持 PNG/JPEG/WebP/GIF，请查看 `.jpg` 联系表、蒙版叠加图、预览对比图与 `.jpg` 成片。
