---
name: photo-grade-retouch
description: 对本地照片文件夹执行专业调色、联网同主题/同服装参考追色、路人与杂物清除、皮肤瑕疵和肤色优化、保守人脸及体态调整。用户发送照片文件夹并要求批量修图、调色、AI 仿色、小红书/抖音热门风格参考、去路人、人物精修时使用。先分析题材/光线/色彩/人物，再设计代表图多方案；经用户选择和反馈后批量出片，保留完整EXIF。
---

# 通用摄影调色与专业人像精修

## 底线

- 原图只读；扫描排除 `豆包修图输出`、`.doubao-photo`、缓存和临时文件。任务与预览放入 `<原文件夹>\豆包修图输出\<任务名>`。
- **先分析，后设计，再预览，用户确认后才批量。** 新任务默认 v2 严格流程，未完成机器分析、实际看图和 `seal-analysis` 时不能生成方案。
- 调色必须依据当张/当组照片的题材、主体、明暗、光比、白平衡、固有色和背景关系；人像精修必须依据正侧脸、遮挡、皮肤、五官、发质、形体与衣物。不能把同一组预设或上一批素材的分析直接套到新题材。
- 热门参考必须真实检索并记录来源、互动证据、调色共性与不确定性；不能把公开参考图当作可直接套用的 LUT，也不能编造“最热门”。
- 用户未选择方案前禁止批量出片。**每套方案必须附当前代表图真实渲染的对应前后效果图，且每个场景组至少一张；人像精修有可靠人脸区域时同时附统一局部细节图。** 必须实际把图片交付给用户查看，路径或文字说明不算已交付。差异不足、参数未识别、区域全部失效、效果图缺失/损坏或质量门禁失败时不得交付。
- 不清空现有 Lightroom 目录/数据库，不删除历史照片；不让 ComfyUI 或插件执行传入节点脚本。真实照片不导入未经用户确认的云端付费服务。
- Sapiens2 及 Normal 因官方许可中的生物特征处理限制只作公开图研究，真实照片生产固定 `semantic=auto/mediapipe`。
- 最终成片必须重读核验尺寸、方向、EXIF、GPS、MakerNotes、ICC；源文件没有的项目单独说明，不能伪称完整保留。

## 执行前读取

1. `references/analysis-and-design.md`：v2 强制分析、方案、场景覆盖和区域调色合同。
2. `references/color-theory.md`、`references/scheme-format.md`：专业调色方法和参数。
3. `references/professional-retouch.md`：专业人像顺序、身份/纹理/语义门禁。
4. `references/trend-research.md`：联网参考与只发送文字描述的隐私边界。
5. `references/toolchain.md`：工具用途和已知限制。

修改或创建 Skill 结构时，若环境提供 `skill-creator-for-work`，同时遵循其规范。始终坚持原图只读与元数据复核，以当前代码和实际测试为准。

## 1. 扫描并查看全部素材

```powershell
python scripts\photo_workflow.py scan --input "照片文件夹" --job "任务目录"
```

`scan` 默认 `workflow-version=2`。RAW 用已验证的 darktable CPU 路径解码。看全部预览/联系表，按实际题材、场景、光线和人物可见程度分组；每组至少选一张代表图，总共 1–8 张。`--workflow-version 1` 只用于旧任务兼容或旧回归，不能用于逃避新任务分析。

## 2. 机器证据 + 实际看图 + 封存分析

```powershell
python scripts\design_workflow.py machine-analysis --job "任务目录" --ids img_0001,img_0008,img_0020
```

查看代表图和 `analysis/masks/` 后，编写 `analysis/visual-analysis.json`：

- 每张照片必须且只属于一个场景组；每个组必须有详细代表图。
- 记录主体、材质/服装、背景、光线方向与软硬、明暗分布、白平衡、关键固有色、色彩冲突、保护重点和不确定性。
- 检测到人脸时，逐代表图补充皮肤、五官、头发、形体/衣物和几何许可；侧脸、小脸、遮挡、背对镜头和非人像不得硬套正脸参数。

```powershell
python scripts\design_workflow.py seal-analysis --job "任务目录"
```

封存得到 `analysis_digest`。分析变化后必须重新封存；确认后改动分析会触发批量锁。

## 3. 设计并真实预览多套方案

需要热门参考时先完成 `references/references.json`，只把照片的文字特征用于联网检索。随后按 `references/analysis-and-design.md` 与 `references/scheme-format.md` 写 2–3 套有明显差异的方案：

- 每套绑定 `analysis_digest`，写清 `design.tone_plan/color_plan/region_plan`；有人脸时写 `portrait_plan`，并用 `design.scene_plans` 逐场景组说明影调、色彩、区域和精修/几何策略。
- 使用 `scene_overrides` 和 `image_overrides` 处理不同光线、题材或单张例外，预览与批量共用同一合并逻辑。
- 需要时使用 `grade.regions` 做背景、主体、衣物、头发、皮肤的独立调整；主体曝光用 `auto_exposure.mode="subject"`，不再只按全图亮度提亮。
- 人像方案真实执行皮肤、光影、五官、发丝、衣料和身体皮肤处理。几何默认 0，只有分析允许且用户明确需要时才开；不能为了“效果明显”改身份。

```powershell
python scripts\photo_workflow.py propose --job "任务目录" --schemes "方案.json"
```

`propose` 会生成真实代表图前后对比、方案总览、逐张调色/精修报告和 `preview-manifest.json`，检查实际方案差异、高光剪裁、色彩体积和专业人像质量。**向用户交付每套方案对应的实际效果图**：方案总览用于横向比较，逐场景组代表图用于核对具体效果；有人脸局部图时一并交付。简洁说明每套的明暗、色彩、区域处理和风险，等待选择及细节反馈。不能只发方案名称、参数、联网参考图或本地路径代替效果图。

实际发送全部图片后，记录本次交付；该命令不代替客户端的图片交付动作：

```powershell
python scripts\photo_workflow.py deliver-previews --job "任务目录" --confirmation "已交付方案总览、每套方案各场景组前后效果图及可用的人像局部细节图"
```

`approve` 和 `finalize` 会复核交付记录、方案摘要、场景覆盖及图片哈希。反馈修改后重新 `propose`，旧交付记录与旧选择不自动继承。

## 4. 路人和杂物（按已确认范围）

背景清除只处理用户确认的对象，不把道具、配饰、透明伞骨架或结构线当杂物。先生成 `detections.json` 和编号预览，逐图决定 `remove`，再执行 `mask_engine` 的检测、渲染与蒙版生成流程。蒙版改动会作废已授权方案，须重新确认。

```powershell
python scripts\mask_engine.py approve --job "任务目录" --confirmation "用户已确认清理范围"
```

LaMa 清除后复核 1:1 边缘和结构线；必要时采用经验记录的独立第二遍局部修补。没有可靠清理对象时保持为空，不为展示效果误删。

## 5. 用户明确选择后授权

```powershell
python scripts\photo_workflow.py approve --job "任务目录" --scheme "方案ID" --confirmation "用户原话或准确复述"
```

确认锁绑定方案、分析摘要、效果图交付清单、源图和清理蒙版。未完成 `deliver-previews` 或效果图发生变化时不能批准；任何变化都要求重新确认。

## 6. 后台批量与逐张质检

```powershell
python scripts\photo_workflow.py finalize --job "任务目录" --format jpg
```

长任务后台执行并轮询日志。雪花等第二输出优先在同一次 finalize 中生成，避免二次 JPEG 压缩；合成效果必须如实说明。

每张成品检查：专业人像身份/纹理/语义门禁、区域调色执行报告、高光与色彩体积、清除边缘、文件尺寸和元数据。错误照片保留 `final_error`，不得混入已验收数量。完成后查看 `final-report.json`，必要时生成联系表并对全部成品人工目检；交付路径、数量、失败项、合成效果和“源即无”的元数据边界。

## 自检

- 严格通用流程：`scripts/design_self_test.py` 用公开人像与三类合成题材验证分析锁、场景覆盖、区域执行、主体曝光、差异检查、逐方案/逐场景效果图清单、损坏图片拒绝、实际交付确认、批准锁、批量和元数据。
- 专业精修：`scripts/professional_self_test.py` 验证 MediaPipe 生产选择、精修真实执行、身份与眼部微调。
- 基础兼容：`scripts/self_test.py` 保持 v1 旧链回归。

合成图和单组真实素材只能证明相应功能/场景通过，不能宣称所有题材无需预览即可稳定出片；每次新题材的代表图确认始终是必要门禁。
