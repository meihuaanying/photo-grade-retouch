# 工具链、配置与边界

实际可用性以每次 `doctor`、依赖检查和代表图运行验证为准。本技能不捆绑商业软件、模型权重或用户照片。

## 路径配置

公开版通过 `scripts/runtime_config.py` 读取环境变量；未配置时使用用户目录下的 `.photo-grade-retouch` 或系统 `PATH`。

| 环境变量 | 用途 |
|---|---|
| `PHOTO_TOOL_HOME` | 模型、临时文件和任务工具的公共根目录 |
| `DARKTABLE_CLI` | `darktable-cli` 可执行文件，用于 RAW 解码 |
| `EXIFTOOL` | ExifTool 可执行文件，用于元数据继承与重读 |
| `COMFYUI_ROOT` | 可选 ComfyUI 根目录 |
| `COMFYUI_PYTHON` | ComfyUI 自己的 Python，避免依赖冲突 |
| `COMFYUI_USER_DIRECTORY` | ComfyUI 用户目录 |
| `PHOTOSHOP_EXE` / `LIGHTROOM_EXE` | 可选人工工具盘点，不是默认自动批处理依赖 |

Windows PowerShell 示例：

```powershell
$env:PHOTO_TOOL_HOME = "D:\PhotoTools"
$env:DARKTABLE_CLI = "D:\PhotoTools\darktable\bin\darktable-cli.exe"
$env:EXIFTOOL = "D:\PhotoTools\exiftool\exiftool.exe"
python scripts\photo_workflow.py doctor
```

## 工具角色

| 工具 | 当前角色与限制 |
|---|---|
| darktable | RAW 主解码入口；默认禁用 OpenCL，以稳定性优先 |
| ExifTool | EXIF/GPS/MakerNotes/ICC 继承、成片重读和逐标签核验 |
| MediaPipe Tasks + OpenCV | 默认人脸关键点、整图及人脸局部分区、保守人像处理 |
| Grounding DINO + SAM2 | 开放词汇候选检测和蒙版细化；候选框及蒙版必须人工审核 |
| Big-LaMa / IOPaint 模型 | 仅清除审核蒙版内的路人和杂物 |
| ComfyUI | 可选的复杂局部生成式补全，不整图重画，不默认启用 |
| Photoshop / Lightroom / Capture One | 可选人工处理工具，不宣称已自动调用 |
| 像素蛋糕 / 冰淇淋 AI 修图 | 仅作功能参考或经用户确认的人工辅助，不是默认依赖 |
| Sapiens2 Seg / Normal | 仅公开图研究；因官方许可中的生物特征处理限制，禁止用于真实照片生产 |

## 默认处理链

`RAW 解码（如需） → 全组看图与场景分组 → 机器/视觉分析并封存 → 联网参考（如要求） → 方案设计与真实代表图效果图 → 实际交付全部方案对应效果图并记录 → 用户选择/反馈 → 审核清理蒙版 → 授权 → 局部清理 → 专业分区精修 → 全局+区域调色 → EXIF/ICC 继承与逐标签核验 → 身份、色彩和视觉质检`

- `design_workflow.py`：机器分析、视觉分析校验、场景组覆盖、摘要封存和方案设计门禁。
- `region_color_engine.py`：主体曝光、区域调色、肤色保护、方案差异和色彩体积检查。
- `photo_workflow.py`：预览、效果图清单、交付确认、批准、批量与最终报告；预览和批量共用覆盖规则。
- `preview-manifest.json`：绑定方案、场景组、效果图及哈希；未实际交付、图片损坏或方案变化会锁定后续步骤。
- 新流程对参数未识别、所有配置区域失效、方案过于相似和确认后分析变化均显式失败，不能静默降级。

## 验证范围

- `design_self_test.py` 使用公开人像与三类合成题材，覆盖分析锁、场景设计、区域执行、主体曝光、逐方案/逐场景效果图、交付门禁、批准、批量及元数据。
- `professional_self_test.py` 检查专业精修真实执行、MediaPipe 生产选择、身份/纹理/语义门禁和未确认出片锁；不会批量出用户成片。
- `self_test.py` 保留 v1 基础兼容回归。
- 合成题材和公开小图只能证明相应功能通过，不能证明所有真实题材无需预览即可达到相同美学效果；每种新素材仍需代表图效果图和用户确认。

## 稳定性与隐私

- 原图只读；真实照片不默认上传云端或商业服务。
- ComfyUI 只绑定 `127.0.0.1`，不要开放到公网；不要重复启动已有实例。
- 模型下载到 `${PHOTO_TOOL_HOME}/models`，固定版本并校验哈希；校验不通过不得加载。
- 蒙版外像素保持原图；清除范围、脸部身份、背景直线、衣物与发丝边缘必须复核。
- 最终文件必须通过 ExifTool 继承并重读元数据；源文件没有的字段如实报告，不能伪造“完整”。
- 同一时间只运行一个 GPU 重任务；低置信检测、异常身份变化、颜色或曝光失败必须返工或报告。

## 开源来源

- ExifTool：https://exiftool.org/
- darktable：https://github.com/darktable-org/darktable
- darktable CLI：https://docs.darktable.org/usermanual/4.8/en/special-topics/program-invocation/darktable-cli/
- IOPaint：https://github.com/Sanster/IOPaint
- Grounding DINO：https://huggingface.co/IDEA-Research/grounding-dino-tiny
- SAM2.1 Base+：https://huggingface.co/facebook/sam2.1-hiera-base-plus
- MediaPipe SelfieMulticlass 模型卡（Apache-2.0）：https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Multiclass%20Segmentation.pdf
- MediaPipe SelfieMulticlass：https://developers.google.cn/mediapipe/solutions/vision/image_segmenter
- Sapiens2 29 类分割（仅研究）：https://huggingface.co/facebook/sapiens2-seg-0.4b
- Sapiens2 License：https://github.com/facebookresearch/sapiens2/blob/main/LICENSE.md
- Sapiens2 表面法线（仅研究）：https://huggingface.co/facebook/sapiens2-normal-0.4b
- 像素蛋糕功能参考：https://www.pixcakeai.com/guide/233147
- 冰淇淋 AI 修图功能参考：https://www.iceai.cc/index

第三方工具、模型和内容许可证归各自权利人；本仓库的 MIT 许可证只覆盖本仓库原创代码与文档，不重新许可这些第三方项目、模型、商标或用户素材。
