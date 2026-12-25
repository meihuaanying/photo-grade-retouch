# 真实联网参考检索与同主题追色门禁

技能要求**每次处理用户新照片时，针对本次题材与服装实时联网检索**当前热门调色案例，并把参考参数真实映射到方案里，绝不靠历史缓存或编造数据。

## 一、强制门禁规则（`reference_research.py`）

文件固定写在 `<job>/analysis/reference-research.json`（**不是** `references/references.json`）。
- **真实用户任务（`scan` 不加 `--self-test`）**：
  - `propose` **绝不能**加 `--fixture-references`。`--fixture-references` 仅允许用于 `scan --self-test` 创建的测试任务，代码会强校验 `job["self_test"] is True`，真实任务用它直接抛 `RuntimeError`。
  - `researched_at`：ISO 8601 格式字符串，填**当前真实本地时间**（如 `datetime.now().isoformat(timespec="seconds")`），有效期 7 天（未来时间偏差也不能超过 1 天，严禁倒签伪造日期）。
  - `queries`：**至少 3 条**真实执行过的查询。`platforms_tried` 集合必须**同时包含 `xiaohongshu` 和 `douyin`**。
    - 平台识别 `_detect_query_platform` 会综合 `query` 文本里的平台关键词（`小红书`/`xhs`、`抖音`、`b站`/`bilibili`）与 `platform` 字段，**按 `xiaohongshu` → `douyin` → `bilibili` 顺序取第一个命中的关键词**：若 `query` 文本同时写了“小红书”和“抖音”两个关键词，会被判为 `xiaohongshu`！此时若你声明 `platform: "douyin"`，代码会直接报 `Query ... mentions xiaohongshu but declares platform douyin`。因此：**每条 query 文本只保留一个平台关键词，并让 `platform` 字段与它一致**。
    - **`queries[*].platform` 枚举白名单（严格区分于 `references[*].platform`）**：`queries` 里 `platform` 字段如果非空，**只能是以下 8 个值之一**：`xiaohongshu`、`douyin`、`bilibili`、`instagram`、`pinterest`、`weibo`、`unsplash`、`500px`（大小写不敏感，`小红书`/`抖音`/`B站`/`xhs` 别名会自动归一）。**严禁在 `queries` 里写 `platform: "web"`、`"google"`、`"blog"`**——会抛 `Unknown query platform label`！通用网页搜索（不特定属于上述平台）可以**省略 `platform` 字段（或留空字符串 `""`）**，仅靠 `query` 文本记录搜索词，该条不会计入平台集合也不报错。
    - 每条 query：`query` 非空（≥3 字，非占位词），`platform`（按上述白名单或省略），`status`（常用 `"ok"` 或 `"blocked_login"`；兼容 `"success"`, `"searched"`, `"access_restricted"`, `"login_required"`），`notes` 写真实检索与页面观察记录。
    - 当 `status` 为 `blocked_login` / `access_restricted` / `login_required` 时，`notes` 必须 ≥6 字写清受阻实情（例如实测到扫码登录弹窗、公开链接数为 0）。
  - `references`：**至少 3 条**真实案例对象（实践中建议 5–8 条覆盖各个场景组），每条必须满足：
    1. `id`：非占位唯一字符串（≥2 字，不能重复）；
    2. `url`：真实 `http://` 或 `https://` URL。严禁 `example.com`、`.test`、`.invalid` 等保留/假域名。URL 域名属于已知平台（`xiaohongshu.com`/`xhslink.com`→`xiaohongshu`，`douyin.com`/`iesdouyin.com`→`douyin`，`bilibili.com`/`b23.tv`→`bilibili`，`instagram.com`→`instagram`，`pinterest.*`→`pinterest`，`weibo.com`→`weibo`，`unsplash.com`→`unsplash`，`500px.com`→`500px`）时，`platform` 若填写必须与识别结果**完全一致**；其他独立域名（如某摄影师个人博客或摄影媒体域名）必须显式填写非空 `platform`，**建议直接填该域名全称（如真实博客域名字符串）**，不要填带已知平台域名的字符串。**把 `xsec_token` 等原始查询参数完整保留在 URL 里**，不要手改截断。
    3. `title`：页面真实标题（≥4 字）。
    4. `analysis`：≥15 字的**具体光影/色调/色彩分析**，且文本中至少包含 `明/暗/光/影/色/调/饱和/对比/肤色/白平衡/高光/阴影`（或 tone/color/light）之一。要写清具体参数（如“高光-40、阴影+35、色温+12、自然饱和-15”）以及为什么适合这组照片，不能只写“很好看很高级”。
    5. `matched_scene_groups`：**非空字符串数组**，列出该参考匹配的场景组 id。全部参考的 `matched_scene_groups` 并集**必须覆盖** `visual-analysis.json` 里所有 `scene_groups` 的 id（`propose` 会调用 `validate_reference_scene_coverage` 强校验覆盖完整性）。
    6. **可核验证据（至少满足一项）**：
       - `published_at` 为含 4 位年份（19xx/20xx）的日期字符串，如 `"2025-05-01"`；**注意：若笔记页面只显示 `11-05` 或 `07-09`（无年份），绝对不要脑补年份填 `published_at`**，改用下面的数字点赞证据；
       - 数值型 `likes`（或 `likes_count` / `engagement_count`）> 0（例如 `"likes": 9668`；显示 `1.6万` 可写数值 `16000` 并在 `interaction_summary` 说明页面原文显示 `1.6万`）；
       - 或 `interaction_summary` 字符串 ≥6 字且**包含真实数字**（如 `"详情页点赞数149，收藏显示xx"`）。
    7. 若确实某篇笔记详情页被反爬/登录墙完全挡住拿不到正文点赞：不要编造数字，设置 `page_not_publicly_accessible: true` 并写 ≥8 字 `access_note` 说明，但此类参考仍要有真实标题与 URL，且**不能**拿它冒充已读到的原文参数（原文参数只写你真实在页面上看到的）。

- **方案与参考绑定**：每套方案的 `reference_ids` 必须是**非空**列表，且每个元素都在上述已验证 `reference_ids` 列表内。`propose` 会把 `reference-research.json` 的 sha256 记入 `proposals.json` 和 `preview-manifest.json`，交付或批准后只要参考文件变了，旧预览/旧交付/旧审批全部失效，必须重跑。

## 二、各平台实测可行的检索方法（2026-12 实测）

### 0. 先按当前客户端实际具备的工具选检索通道（按优先级从高到低）
1. **通道 A：豆包工作内置已登录浏览器（当前环境有 `browser-operator` / `omni_device_use` 时首选）**
   - `general_search` 直接搜 `site:xiaohongshu.com ...` 效果很差（常返回营销软文、开发文档或无关页面），不要只靠它拿小红书笔记。**首选豆包内置浏览器（`browser-operator`，浏览器 `browserId: 'bib'`）已登录会话**。
   - 使用前阅读 `browser-operator` 的 `SKILL.md`，通过 `omni_device_use` 工具执行 `gcu` 脚本：`listTabs` 后用 `gcu.createBrowserTab` 开**独立临时标签**检索（**绝不覆盖用户正在浏览的标签**——用户当前打开的小红书笔记页或其他网页必须原样保留），检索完用 `await tab.close()` 关闭临时标签，保持用户原标签不动。具体页面 DOM 提取方法见下方「### 1. 小红书」与「### 2. 抖音」。
2. **通道 B：DSH / 其他 Agent 自带的浏览器、MCP 浏览器或 Computer Use 工具（当前会话工具列表里真实存在时）**
   - 先检查本轮工具列表：若确实存在浏览器类工具（例如 `stagehand_tabs`/`stagehand_navigate`/`stagehand_observe`/`stagehand_extract`、MCP Playwright/浏览器工具、官方 Computer Use 工具），**先读工具 schema 确认参数名再调用**，只调用列表里真实存在的工具名（不要凭空调 `omni_device_use` 或 `gcu`，它们在 DSH 里不存在）。
   - 只开独立的新标签/新页面做检索（用完关闭，绝不抢占或覆盖用户已打开的标签页），不绕过验证码或平台安全机制。小红书/抖音页面字段提取思路参考下方对应小节。
3. **通道 C：只有网页搜索与抓取工具时（DSH 标准配置只有 `web_search` + `web_fetch`，无浏览器）**
   - DSH 工具签名：`web_search` 参数为 `{"queries": ["查询1", "查询2", ...]}`（一次可传 1–10 条，返回摘要与来源 URL 列表）；`web_fetch` 参数为 `{"url": "https://..."}`（把网页 HTTP 正文解码为文本返回）。
   - 完整执行流程：
     1. **先分别尝试小红书和抖音**（满足 `platforms_tried` 双平台门禁）：
        - 调用 `web_search({"queries": ["小红书 <本次主题/服装> 调色参数", "抖音 <本次主题/服装> 调色教程", "<本次主题> 胶片感 调色 高光 阴影 色温 参数"]})`（≥3 条查询，按实际题材编写，并与你写进 `reference-research.json` 的 `queries` 记录对应真实发生的搜索）。
        - 从返回的来源 URL 里挑出真实的小红书/抖音页面链接（完整保留 query 参数），用 `web_fetch({"url": ...})` 尝试抓取 1–3 个详情页。
        - 若 `web_fetch` 返回的是登录页、扫码提示、验证/安全拦截页、空壳 HTML 或明确报错，**如实记录**：
          - 该 query 项写 `status: "blocked_login"`，`notes` 写 ≥6 字真实观察（如 `"web_search 返回真实结果链接，但 web_fetch 抓取小红书详情页仅得到登录引导页，未返回正文调色参数；抖音网页未登录同样受登录墙限制"`；若某平台拿到了真实公开正文，该平台对应 query 写 `"ok"` 并写真实读到的信息）；
          - 若把抓不到正文的平台真实 URL 放进 `references`（`title` 可用 `web_search` 返回的真实标题，须 ≥4 字），必须设 `page_not_publicly_accessible: true` 和 ≥8 字 `access_note`，且 `analysis` 里**只能写公开标题/搜索摘要能看出的风格倾向并明确注明“详情页登录墙未读取原文参数”**（仍需 ≥15 字且含明暗/色彩词汇），**绝不可编造该笔记的 Lightroom 参数或点赞数**。这类受阻条目只作补充，主力参考用下面已核实正文的公开来源。
     2. **补足 ≥3 条有真实可核验证据的公开参考**（主力来源，覆盖所有场景组）：
        - 用 `web_search` 搜索**无需登录即可公开访问全文的调色教程/案例**：例如公开摄影教程网站、摄影师博客、可公开读取的 B 站视频/专栏页面（`platform` 写 `"bilibili"`）、500px/Unsplash 公开作品页（`platform` 分别写 `"500px"`/`unsplash`）或微博公开帖（`platform` 写 `"weibo"`）。用 `web_fetch` 实际读取每个候选 URL 的正文。
        - **只收录 `web_fetch`（或真实浏览器）实际返回内容里读到了 `title`（≥4 字）、具体光影/色调特征或参数，且有真实日期（`published_at` 含 4 位年份）或真实数字互动量（`likes`/`engagement_count`/`interaction_summary` 含数字）的页面**（至少凑齐 3 条，全部 `matched_scene_groups` 并集覆盖所有 `scene_groups`）。`analysis` 写你从该页真实正文总结出的明度/对比/色温/色彩偏移与映射思路（≥15 字且含明暗色彩词）。
        - 若某页面 `web_fetch` 返回内容里没有日期或数字互动证据，不要编，换其他能读到真实证据的页面，或在确有受阻证据时按上面的 `page_not_publicly_accessible` 规则诚实标注。
     3. **如实向用户披露来源**：在第 8 步给用户看方案时，明确说明“小红书/抖音网页在当前客户端无已登录浏览器环境下被登录墙拦截，本次参数参考主要来自哪些可公开访问网页，未编造站内点赞数或原文参数”。若用户愿意先在自己的浏览器里登录小红书/抖音，你也可在可用浏览器工具下重跑检索更新 `reference-research.json`（改参考后旧预览自动失效，需重跑 `propose` 再交付预览）。

### 1. 小红书（使用通道 A 内置浏览器时的 DOM 提取细节）
- 优先用已登录的豆包内置浏览器（`browserId: 'bib'`）会话检索，下面为新版页面实测有效的提取方法。
- **搜索结果页（`/search_result?keyword=...`）新版混淆类名适配**：
  - 不要用旧版 `section.note-item`（新版可能返回空）。实测有效做法：`goto` 后先 `await new Promise(r=>setTimeout(r,2200))`（或 `waitForTimeout`）等 SPA 渲染，然后在 `page.evaluate` 里遍历 `Array.from(document.querySelectorAll('section'))`，过滤出内部存在 `a` 且 `new URL(a.href).pathname` 以 `/search_result/` 或 `/explore/` 开头且 `innerText` 非空的卡片；
  - 卡片标题链接取该 `a.href`（含完整 `xsec_token`），标题取链接 `innerText` 或卡片内文本；
  - 作者与日期：在卡片内找 `a[href*="/user/profile/"]`，其 `innerText` 常为两行（作者名、`07-09` 或 `2025-05-01` 或 `3天前`）；
  - 卡片点赞数：找卡片内文本匹配 `/^[\d.,]+([万wW]\+?|\+)?$/` 的叶子 `span`。
- **笔记详情页参数与精确互动数**：
  - 直接 `goto` 搜索结果中的完整 URL（浏览器会自动跳转为 `/explore/<id>?xsec_token=...`，把最终 `location.href` 作为参考 `url` 记下）。
  - 正文在 `div#detail-desc`（或 `.note-text` 等正文容器），完整读出 `innerText`（里面常有完整 Lightroom 数值：曝光、对比度、高光、阴影、白阶、黑阶、色温、HSL、分离色调/颜色分级、颗粒等）。
  - 日期在底部时间元素（如 `2025-05-01` 或 `编辑于 2025-05-01`；若只有 `MM-DD` 就只取日期原文做参考，不填含年份 `published_at`）。
  - **点赞数精确提取**：详情页 `.like-wrapper .count` 会匹配到**当前笔记点赞+下方推荐卡片点赞**多个元素！**只取第 1 个**（`.like-wrapper .count` 列表 index 0 是本文点赞；本文收藏/评论通常在其相邻的 `.collect-wrapper` / `.chat-wrapper` 内）。不要误把推荐笔记的点赞当成参考笔记的点赞！
  - 若未登录弹出登录浮层遮罩，不要尝试绕过平台安全机制；改用公开可见卡片信息（含数字点赞）并如实记录正文受限，或换可公开访问的网页来源（如 B 站专栏/视频页）补充。

### 2. 抖音（如实尝试，登录墙绝不造假）
- 实测未登录状态下访问 `https://www.douyin.com/search/...` 会弹出**“登录后即可搜索更多精彩视频”**扫码登录弹窗，页面内公开 `a[href*="/video/"]` 链接数为 **0**。
- 若已登录账号可用则正常记录真实视频链接、标题、发布时间与点赞数；若未登录受阻，**诚实记录 query 项**：
  ```json
  {"query": "抖音 冬日雪景人像 调色参数", "platform": "douyin", "status": "blocked_login",
   "notes": "实测抖音网页版搜索弹出‘登录后即可搜索更多精彩视频’扫码登录弹窗，未登录状态公开视频结果链接数为0；未编造抖音链接或点赞数，补充已登录小红书详情页真实参数参考。"}
  ```
- 这也满足门禁“两个平台都尝试过”的要求（`platforms_tried` 含 `douyin`）。在向用户汇报方案时，也要如实告诉用户“抖音网页未登录被登录墙拦截，本次参考主要来自小红书已核验详情页与公开可访问案例”，保持透明。

### 3. 其他公开可访问来源（B站、Pexels/摄影师博客、500px、官方 RAW 教程等）
- 作为真实补充参考完全允许（B 站域名 `platform` 写 `"bilibili"`、500px 写 `"500px"`、Unsplash 写 `"unsplash"`；URL 域名不在 `KNOWN_PLATFORMS` 内的独立博客/网站时 `platform` 必填非空，建议直接填该域名全称）。
- 同样只写真实读到的标题、发布日期（含年份）/播放量点赞数与影调色彩参数。

## 三、从参考参数到本次原片方案的折算方法（追色不是抄数字）
参考案例的原片曝光、相机 Log/RAW 曲线、镜头色温与用户原片不同，直接照搬数值容易过曝或严重偏色。正确做法（写进 `design.reference_basis`）：
1. **提炼参考的色彩结构而非死数字**：例如日系参考“高光大幅压回、阴影提起、黑位微沉、阴影偏青蓝高光偏暖、橙明度微升”——这是结构；折算成 `grade` 时按用户原片高光溢出量决定 `highlights`（如 -30~-45 而非无脑 -91），按原片色温决定 `temperature`（原片已偏冷就不再大幅 -12）。
2. **分离色调/色彩分级的色相映射**：把参考作者给的 H/S（如阴影 H212 S2 / H207 S18）换算成对应的低饱和十六进制颜色（如 `#2F5C96`），`strength` 用 8–24 还原“微冷蓝阴影”的程度感。
3. **用 `scene_overrides` 做同风格跨题材适配**：例如“清透日系”用于人像时蓝调阴影通透好看，但同样强度的蓝阴影直接套在暖色牛肉汉堡上会让肉发灰发冷。在 `scene_overrides["<美食组>"]["grade"]` 里保留整体曝光与柔光骨架，但收回 `temperature` 冷偏移、保住暖食欲高光——并在 `design.scene_plans` 里说明这一取舍。
