# 专业自然人像精修引擎与边界规范

对应脚本：`portrait_pro_engine.py`（算法实现）、`retouch_engine.py`（参数校验 `validate_retouch_overrides` 与调度）、`professional_preview.py`（给用户做精修档位 A/B 对比预览）。

## 一、核心原则：聪明、自然、像本人

1. **原图像素优先，绝不换脸**：不用 GFPGAN/CodeFormer/SUPIR 一类生成式整脸重绘做默认精修（它们会改五官比例、丢失个人痣/特征痣、把皮肤换成通用 AI 皮）。本引擎所有操作都是在**原照片像素**上做受语义蒙版约束的光影、色彩、频率和局部对比调整，外加受严格参数保护的非刚性网格微形变（默认关闭）。
2. **几何变形默认全 0（铁律）**：以下四个几何滑块在 `PRO_DEFAULTS` 中全部默认为 `0.0`：
   - `face_slim`（瘦脸/收下颌）
   - `nose_slim`（瘦鼻）
   - `eye_enlarge`（大眼）
   - `body_slim`（瘦身/塑形）
   **只有在用户在本次对话中明确要求“瘦脸一点/眼睛放大一点/身材修瘦”等时**，才允许在 0–1 内开启极克制的幅度（例如 0.08–0.25，绝不一上来拉满），并必须在面部细节效果图中让用户亲眼过目确认。`design.portrait_plan.geometry` 和 `design.scene_plans[有人组].portrait_geometry` 必须如实写明是否保持全 0。
3. **身份与真实感保护**：`identity_guard` 默认保持 `1.0`；`normal_relight`（法线重打光）默认 `0`（容易把脸部光影改假、产生 CG 感），无用户明确要求保持 0。
4. **非人像题材不误入人像精修**：
   - 检测层：`detect_faces`（含 `_whole_frame` 兜底、tile 与水平镜像补检）全部经过统一 `_accept` 过滤：椭圆长宽比 `_face_oval_hw_ratio >= 0.85` 且 `FACE_OVAL` 内 MediaPipe 皮肤类标签占比 ≥ `0.35`（异常退回 YCbCr 肤色比时也有比例门槛）。`detect_landmarks(pose=True)` 经 `_pose_is_plausible_human` 过滤：肩宽/画面对角线比 ≥ `0.05`、躯干中轴偏离竖直 ≤ `38°`、躯干多边形内非背景人体语义占比 ≥ `0.40`。因此猫、暖色沙发、食物不会被当成脸去磨皮。
   - 方案层：对纯非人场景组，在 `scene_overrides` 里设 `"retouch": {}` 完全跳过精修（`_process_pixels` 根据真实像素改动均值判定 `retouch_applied`，无改动不会假标“精修”）。

## 二、`retouch` 合法参数与范围（`retouch_engine.PRO_RANGES`）

v2 严格任务 `engine` 必须写 `"professional"`，`semantic` 写 `"mediapipe"`（纯 MediaPipe 模型，许可清晰）或 `"auto"`（默认优先 MediaPipe）。

只允许以下键（写 `skin_smooth`、`jaw_lift`、`blemish_heal`、`beauty` 等自造键名会直接抛 `Unsupported retouch keys`）：

| 参数键 | 合法范围 | 默认值 | 摄影修饰作用与建议 |
|---|---|---|---|
| `engine` | `"professional"` | `"professional"` | 专业自然精修引擎 |
| `semantic` | `"auto"` / `"mediapipe"` / `"off"` | `"auto"` | 语义分割来源；建议 `"mediapipe"` 保证分区准确 |
| `blemish` | 0 ~ 1 | 0.5 | 局部斑点/痘印/临时小瑕疵淡化（保护持久特征与皮肤纹理），人像推荐 0.25–0.45 |
| `smoothing` | 0 ~ 1 | 0.32 | 皮肤中频平滑（匀开粗糙颗粒与毛孔凹凸观感），保守推荐 0.15–0.32，**绝不拉满** |
| `even_tone` | 0 ~ 1 | 0.32 | 肤色均匀（缩小脸颊泛红、局部色块、肤色不均的色度方差） |
| `brightness` | -0.1 ~ 0.1 | 0.012 | 皮肤亮度微调（非常敏感，0.02–0.04 已是可见提亮，不要给 0.1 满值） |
| `texture` | 0 ~ 1.5 | 0.96 | 皮肤纹理保留强度（越高越保留原毛孔细节，自然修图建议 0.95–1.1） |
| `dodge_burn` | 0 ~ 1 | 0.48 | 数字双曲线/中性灰式光影修饰（柔化眼袋阴影、法令纹暗影、额头鼻翼油光，强化面部立体过渡而不动五官形状），推荐 0.25–0.45 |
| `under_eye` | 0 ~ 1 | 0.48 | 眼下阴影/黑眼圈柔化（保留卧蚕，不把下眼睑磨平成纸片） |
| `feature_clarity` | 0 ~ 1 | 0.30 | 五官清晰度与神采（眼睛虹膜/睫毛微对比、唇部轮廓、眉形细节；含**眼白去黄**） |
| `hair_detail` | 0 ~ 1 | 0.30 | 头发丝局部细节与光泽层次 |
| `hair_finish` | 0 ~ 1 | 0.18 | 发质柔顺度与毛躁碎发飞散光泽收敛（基于头发分割蒙版，保持发色自然） |
| `cloth_finish` | 0 ~ 1 | 0.18 | 衣物平整度/局部褶皱光影柔化与面料质感整理（西装、衬衫、针织物） |
| `body_skin_finish` | 0 ~ 1 | 0.22 | 颈部、锁骨、手臂等面部以外身体皮肤的匀肤与色差衔接（避免脸白脖子黄） |
| `background_finish` | 0 ~ 1 | 0.0 | 背景纯净度/柔和度整理（轻度减少背景噪点杂色干扰，不替代去路人） |
| `face_slim` / `nose_slim` / `eye_enlarge` / `body_slim` | 0 ~ 1 | **0.0** | 几何变形，默认全 0，仅用户明确要求时小开 |
| `normal_relight` | 0 ~ 1 | **0.0** | 法线重打光，默认保持 0 |
| `identity_guard` | 0 ~ 1 | **1.0** | 身份特征保护强度，保持 1.0 |

- 非人像组在 `scene_overrides` 中写 `"retouch": {}`：注意校验器对空对象直接返回 `{}` 并在 `_process_pixels` 中跳过精修。若想保留默认精修又不改动某参数，可省略该参数（用 `PRO_DEFAULTS`），但若只想纯调色不设精修，写 `{}` 最干净。
- 严禁在 `retouch` JSON 里写 `allow_restricted_research` 或任何 `_` 开头的内部键（Sapiens2 仅限外部研究脚本内部调用）。

## 三、重点细节的专业处理机制

- **眼白去黄不发蓝**：眼部与虹膜/瞳孔定位后构造眼白蒙版（排除虹膜、瞳孔、睫毛、皮肤），在 Lab 色彩空间压低正 `b*`（黄度）向自然中性灰白靠拢，并设中性 `b*` 目标下界防止过矫正成蓝眼白（相关回归测试见 `unit_self_test.py` 中 `Eye-white de-yellowing removes positive b* yellow without blue cast`）。
- **保留皮肤纹理的匀肤**：皮肤蒙版避开五官开孔（眼、鼻孔、唇线）与头发/衣物边界，经羽化后只在真皮层频域做方差收缩，不破坏高频毛孔与痣点；`dodge_burn` 只在低频亮度场平滑光影过渡，所以不会出现“塑料皮”或“糊墙感”。
- **颈面与身体衔接**：人像特写常被忽略的是脸修白了脖子还是黄暗的。`body_skin_finish` 对身体皮肤语义区域做对应匀肤提亮，让面部与脖子/胸口过渡自然。
- **发型发质**：区分 `hair_detail`（提局部发丝锐度，干枯毛躁发慎用高值）与 `hair_finish`（柔化毛躁碎发散光、提升绸缎光泽感）。不改变头发颜色与发缝位置。
- **服装与体态**：`cloth_finish` 整理衣物局部杂乱褶皱光影，不改变服装版型和 logo 文字。身形轮廓默认不动；人物背景有直线建筑/门窗框时，更不应开 `body_slim`/`face_slim`（液化会拉弯背景直线，一眼假——这也是默认几何全 0 的重要原因之一）。

## 四、精修方案确认前的局部 A/B 对比工具（可选但推荐）

当用户对人像精修轻重拿不准，或需要在选定大调色方向前先看精修力度 A/B（例如“自然保守档” vs “精细立体档”），运行：

```powershell
# PowerShell 写法（换行符为反引号 `；若写单行命令也可直接空格连写）；bash 写法见下方注释
& '<PYTHON>' '<SKILL_DIR>/scripts/professional_preview.py' `
  --job '<job目录或job.json路径>' `
  --out '<全新的独立预览目录>' `
  --ids img_0001,img_0005 `
  --semantic mediapipe `
  --variants natural,sculpted
# bash 环境：去掉开头的 & ，行尾换行符改用 \ 连接
```
- 该脚本对 `<job>` 只读，所有产物写入 `--out` 指定的新目录。
- `--ids` 省略时优先自动挑选 `machine-analysis.json` 中 `faces_detected > 0` 的代表记录（修复后不会混入九宫格物件、猫等非人脸图行）。
- 对无脸图不会生成空黑“面部细节行”；整图总览与面部细节总览按各自实际行高独立堆叠（产物：`专业精修方案总览.jpg`、`专业精修面部细节总览.jpg`）。用图片查看工具（豆包 `Read` / DSH `read_image`）查看后按第 8 步对应客户端渠道发给用户过目。
- 若用户反馈“脸还不够干净”或“磨皮太重了”，根据反馈微调 `blemish/smoothing/even_tone/dodge_burn`（每次步进 0.05–0.1），改入对应方案的 `retouch` 后**必须重新走 `propose` → 用当前客户端对应渠道展示新效果图（豆包 RichMediaCard / DSH 正文图片链接） → 用户确认**流程，不能在用户批准后直接偷改参数跑 `finalize`（方案 SHA256 与 `approval_token` 门禁也会拦截不一致的偷改）。
