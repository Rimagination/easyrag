# EasyRAG 开发指南

[回到首页](../README.md) · [用户指南](guide.md) · [示例验证](benchmarks.md) · [优化目标与选型规则](optimization.md)

这里的命令默认在仓库根目录执行。使用 Windows 安装包的读者可以直接在 Codex 里提问。

[本机运行](#本机运行) · [检索与查证](#从全库检索到原文查证) · [接入来源](#接入来源) · [成稿核查](#写作偏好与成稿核查) · [开发安装](#在-codex-安装开发版本)

## 开发构建与恢复

推送到 main 或向 main 提交 PR 后，GitHub Actions 在 Windows x64 上运行回归测试。准备发版时，同步提高 `.codex-plugin/plugin.json`、`pyproject.toml` 和 `src/easyrag/__init__.py` 的版本号，运行 `uv lock` 更新锁文件，在 `CHANGELOG.md` 添加对应的二级标题和说明。一并推送到 main 即可。

测试通过且版本高于推送前的版本和已有正式标签时，工作流会逐文件验证安装包，创建指向本次提交的 `vX.Y.Z` 标签和 Release，附带 Windows x64 ZIP、SHA-256 校验文件和本版更新记录。普通文档更新不发包。需要补发未打标签的当前版本时，在 [Actions](https://github.com/Rimagination/easyrag/actions/workflows/release.yml) 上选择 main 后手动运行。已有标签不会被覆盖。

发布只用 Python 3.11 执行 `python scripts/build_release.py <新目录>`。同版本对应同一份已审源码，使用 `python scripts/build_release.py <目录> --verify <压缩包>` 逐文件复核。版本记录见 [CHANGELOG.md](../CHANGELOG.md)。`stage_plugin.ps1` 是 PowerShell 7 开发脚本，其输出可含个人配置，禁止用于分发。

安装后，使用受管市场 `%LOCALAPPDATA%\EasyRAG-Plugin\marketplace\plugins\easyrag\.mcp.json` 中注册的 Python 启动 `-I -X utf8 -m easyrag.lifecycle`。可加 `--home <资料库目录>`，随后使用下列子命令。日常检索无需执行。

- `status` 查看服务与数据种类。`stop` 退出，`start` 启动本机阅读器。自启脚本的 `-Status` 与 `-Disable` 用于查看和停用登录启动。
- 关闭读写会话并停止服务后，`backup <全新备份目录>` 备份派生数据和项目。`restore <备份目录>` 恢复到全新目标库，原件与共享模型需另行保留。备份含敏感资料，只放在可信位置。更换设备或原件路径后需重连、重新导出。
- 仅卸载插件会保留用户数据。确需清理时先查看范围，经确认后使用 `clear <新隔离目录> --confirm CLEAR`，先做校验备份再移出。额外的 `--include-history` 含历史课题和稿件，`--include-preferences` 涉及共用写作偏好，`--include-logs` 涉及已识别的本机日志，须分别确认。清理后旧链接可能失效。归档导入缓存、共享模型及未识别文件保留。此操作可恢复，不承诺彻底擦除。

EasyRAG 通过本地 MCP 服务（stdio）向 AI Agent 提供科研资料检索工具，同时提供 Codex 插件和 CLI。它返回论文、证据原文、PDF 物理页、可用的页内位置与对应文件版本。Agent 可以逐页阅读、查看表格和核对已引用的证据。

## 在多个会话之间复用只读检索服务

需要跨进程复用模型和内存中的已有向量时，可以单独启动 `easyrag --home <已有索引目录> resident --port 8744`。服务仅监听本机 127.0.0.1。默认的 stdio 入口保持可用。普通插件进程不会自动接入另一个进程的常驻服务。

1. 让服务和客户端继承同一个随机环境变量 `EASYRAG_RESIDENT_TOKEN`。使用密码学安全的随机源生成至少 32 个随机字节，编码为无填充的 URL 安全 Base64。密钥不要放在命令行、项目或配置文件中。
2. 先核对已有索引对应的嵌入服务和重排模型。为服务进程设置所需的 `EASYRAG_WORKSPACE_SOURCES` 来源白名单。不同权限范围用独立的服务、端口与密钥。拥有密钥的本机客户端可以读取该范围内的资料。
3. 客户端使用 Streamable HTTP MCP，地址为 `http://127.0.0.1:8744/mcp`，Bearer 认证变量名为 `EASYRAG_RESIDENT_TOKEN`。一次查询只选一个检索入口。此入口只提供只读工具，添加和刷新来源仍用原入口。停止服务用 Ctrl+C。
4. 用 `easyrag_investigate` 批量核查 PDF，每次 1 至 12 项，每项保留原问题 `question` 和 1 至 10 个 `fields`。按已知信息填写原文检索词 `terms`、题名片段 `title`、作者原名 `author`（多位作者用分号分开，每位都须匹配）、发表年 `year` 和 `doi`，不猜测缺失信息。字段可用短标签，或用 `metric` 与可选 `group`、`comparator`、`condition`、`unit`、`significance`。

   有题名、作者或 DOI 线索时，先看 `identity.requested` 和 `identity.state`。年份仅作附加约束。`front_page_match` 表示候选通过了首页和元数据核对，同名作者、封面或缺失署名仍需核实。`ambiguous`、`unresolved` 或原件不符时，按原文作者、题名或 DOI 独立搜索并打开目标页。

   每题至多一次全库换词，每篇候选至多导航前 600 段，常规补查至多 3 页和 2 处页界。跨语言时可在已有结果之外补查 1 页。按 `refs` 读取同一响应中的 `evidence` 和 `documents`。`literal` 只确认原文数值。保留已核实字段，按 `recovery.fields`（从 1 开始）和 `search_keys` 独立复查候选、冲突和缺失项。逐项核对条件、图表、跨页续句的 `check_pages` 和出处，扫描页按需 OCR。混合检索或本地重排不可用时留意降级警告。

   批量取证调用 `easyrag_extract_evidence` 时优先一次按序返回。仅需分批时传入 `stream=true`，按从 1 开始的 `position` 对应原始问题。收到 `partial` 先处理这批，收到 `partial` 或 `pending` 后只传相同来源与 `job_id` 续取，直至 `complete`。同页补充句单独标识，不能跨句拼接比较对象或数值。保留年月和阶段词。`conditions` 仅提示摘录中的条件，`separate_conditions` 提醒区分同文中的不同阶段或口径。检查 `unconfirmed_conditions`，定向取值时排除 `period_mismatch` 和 `other_condition`。带年月标题的报告若出现 `possible_value_conflict`，请并列原页和数值，勿自行合并。条件识别是有限的中英文规则，未标记也须核对分组。任务编号仅在当前服务有效。
   可在首轮按题提供 `retry_queries`，与问题一一对应，每题至多一个备选表达（不超过 600 字符，空字符串跳过）。只对未命中、关键标识缺失、条件未确认或上下文不足的问题补查一次。相同检索在批内复用，来源范围、原始问题与必需标记不变。初次已报告冲突或来源不可用时不自动补查。流式结果按原位置只交付一次，续取无需再传备选词。
   补查可汇总同一文档、同一版本、同一物理页中不同片段的检索词，只用来定位候选页。数值仍取自重新打开的原页。\`header_matches\` 仅列出在页首匹配到的提问线索，不证明论文身份或指标与数值的对应关系。
   触发补查后，`retry` 为 `review` 表示新候选待核，`conflict` 要求核对分歧，`no_improvement` 或 `unavailable` 表示沿用首轮结果。不要把备选问题当作判据，也不要原样重试。必要时独立查阅原件。
   具备独立查库能力时，调用和续取都可传 `compact=true`。中英文混合问题里，若年份、拉丁字母名称或缩写等线索全部未见于标题及摘录，只返回补查提示和省略数量。该启发式可能漏掉有用摘录，默认关闭压缩。每项的 `handoff.status` 和 `handoff.action` 提示下一步。先读已返回的证据，按条件或表头消歧，冲突并列两侧出处。无命中可改换检索词，非 PDF 命中改查原生位置，来源已变化或断开则重新检查版本与权限。工具报错时保留上批结果，使用仍有权限的普通检索或原件阅读。禁止用旧缓存绕过权限。
   Python 本地流程可对本次响应调用 `fallback.draft(model, question, labels, item)`。它使用已配置的本地生成模型，按字段返回从 1 开始的摘录编号和核查动作。仅 `VERIFIED / literal_pair` 表示摘录中存在独立的标签与数值原文，引用前还要判断研究对象和条件。批处理用 `fallback.draft_batch(model, questions, labels, items)`，本批模型不可用时跳过后续生成，保留原始取证结果，单题格式错误只影响该题。该适配器不在默认 MCP 路径加载生成模型，也不会自动连接云端。

## 批量查证多篇论文

已有索引对象 `index` 时，可在 Python 调用端复用一个本机 Codex 进程。每题开启新的只读临时会话。方法章节跨页时，检索先识别连续页上的方法正文，在结果、讨论或参考文献等标题前截断评分范围。返回的原文仍保留 PDF 物理页边界。

```python
from easyrag.agent_tools import AgentTools
from easyrag.agent_batch import AgentBatch

with AgentTools(index) as tools:
    with AgentBatch([tools], cwd=paper_folder, model=answer_model, executable="codex.exe") as agent:
        for question in questions:
            result = agent.ask(question)
            print(result["answer"], result["seconds"], result["usage"])
```

`paper_folder` 指向本次允许使用的目录，`answer_model` 指定已登录 Codex 可用的回答模型。调用前沿用原有的资料库和来源范围。该接口需要支持 `app-server --stdio` 的 Codex CLI，使用已有登录与配置，关闭子进程的联网检索、Shell 和非指定工具。工具服务只监听本机随机端口，凭据只传给子进程。常规单次检索无需启动它。

单题计时包括启动临时会话、作答和取消订阅。会话在服务中可能短暂保留，后续问题不会恢复该会话。退出上下文时统一关闭子进程和工具服务。比较批次总耗时请在最外层计时，并计入自行执行的检索预取。

## 本机运行

需要 Python 3.11+ 和 uv。EasyRAG 把数据写入自己的索引目录，由 `--home` 或 `EASYRAG_HOME` 指定。Windows 默认使用 `%LOCALAPPDATA%\EasyRAG`。

```powershell
uv sync --locked
uv run easyrag add-source papers folder "D:\your-pdfs"
uv run easyrag refresh papers
uv run easyrag search "延迟测验的回忆正确率 delayed recall accuracy"
uv run easyrag search "练习间隔与记忆保持" --profile deep --variant "spaced practice and delayed recall"
```

- `fast` 返回单条证据。 `balanced` 融合正文和元数据召回，优先返回不同的证据页。 `deep` 增加基于检索结果的词法扩展。
- 若已有 Docling JSON 导出，在注册时加 `--layout-dir <导出目录>`。EasyRAG 依据 Docling 的原文件哈希字段匹配对应版本，保留文本块、图注和表格位置。
- 内置版面解析失败时会用 PDFium 尝试提取逐页文字。恢复片段的 `locator.parser` 为 `pdfium`，并保留原文件和物理页。
- `cite <evidence_id> ...` 返回带文件版本检查的引用包，便于写入综述和数据表。
- `read <evidence_id>` 返回原文、同页上下文和源文件版本状态。 `read-page <document_id> <物理页>` 可加 `--tables`，优先返回 Docling 的单元格，否则尝试识别 PDF 中有线框的表格。
- 原 PDF 没有文本时会留下需 OCR 的页号。可在 Docling 端做 OCR 再导入 JSON。若 PDF 有明确页标签或 Docling 读到唯一的独立页脚页码，输出 `page_label`，同时保留物理页。
- `refresh` 检查文件变化并事务更新索引。被移除的文件会在完整扫描成功后移出检索索引。 `--limit N` 可小规模检查来源。使用 `--force` 重新解析全部内容。
- 对已有文字层的千篇库，可用 `refresh <source> --pdf-parser pdfium` 快速建立原版 PDF 的逐页全文索引。后续刷新时用相同选项即可沿用该解析方式。
- `import-pages <manifest.json>` 可导入逐页 OCR 与表图数据。EasyRAG 按原 PDF 哈希和页尺寸验证输入，OCR 段落进入全文索引。文件版本相同时，重新解析会保留导入结果。

## 从全库检索到原文查证

初次对照若有缺项，保持问题、资料范围、研究描述及顺序不变，将原先的研究编号传给 `retry_studies`，例如 `[2, 3]`。补查按文内低频词和单位重新选择局部原页，返回的编号沿用原请求。应只补未完成项。题名相近、缩写歧义、指标口径不一致时需人工复核。

多篇 PDF 比较使用 `easyrag_compare_evidence(question, studies, sources)`。可把公共指标放在 `question`，在 `studies` 传入 1 至 6 条研究描述，也可在原问题中用 ①②③ 编号。工具最多返回 6 段原页摘录。`studies[].passage_numbers` 从 1 开始编号，指向 `passages`。研究编号只标识请求位置。先核对文件身份、原页和指标，再使用取值。检查 `missing_studies`、`unavailable` 和 `warnings`，避免将读取失败解释为原文未报告。相同资料来源范围适用于全部子查询。

多字段抽取、跨论文比较和综述使用证据判断流程。`easyrag_begin_evidence_check` 保留原问题、来源、论文范围和纳入条件，用各项要求的检索词补充首轮召回，返回简明的篇目候选。`easyrag_record_evidence` 把回读核过的数值或结论绑定到具体要求，并按 DOI、文件和已知重复数据归并研究。`easyrag_follow_up_evidence` 每轮只定位一个缺项或反例方向，返回最多一个原页位置。

达到要求、等待读原页、局部缺证、已用完本轮检索预算和需要库外补查是不同的状态。库外选择仅对当前问题生效。开放式综述会安排反例或适用边界检查，系统综述仍需独立的检索与筛选方案。回答引用和证据表可带上本次 `check_id`，以便后续复核。

在 Codex 里直接提问即可搜索已接入的资料库。点回答里的引用，可以在查看器里核对 PDF 原页、原句或表格单元格。需要留档时，可以在查看器里保存到课题，也可以直接在 Codex 里提出保存。文件改名或移动后，刷新资料库即可让旧引用找到内容完全一致的 PDF。

Windows 用户可以用 `scripts/install_workspace_autostart.ps1` 将已安装的 EasyRAG 查看器设为登录后静默运行。升级时加 `-Activate` 可以立即启用新版查看器。安装时通过 `-RegressionCases` 登记的旧引用，会在每版查看器首次启动时自动回读，结果写入运行目录的 `regression-result.json`。旧引用继续使用本机地址 `127.0.0.1:8743`。也可以用命令打开本机工作台。

    uv run easyrag --home <现有索引目录> workspace

在浏览器里创建课题，选择全库或指定资料范围，然后直接提问。问答、逐项证据和手写笔记保存在索引目录的 research.sqlite。点选证据可看原页或单元格，课题支持导出 Markdown 和 Excel。关闭工作台以后，可用同一命令和索引目录重新打开课题。自定义 Codex 数据目录可通过 CODEX_HOME 指定。

工作台发起的 Codex 课题问答若返回答案却未记录成功的资料查询，会在原有 420 秒时限和资料范围内重试一次，可能增加一次主控调用。仍未查证时提示失败，不把未查当成无结果。越界工具调用直接拒绝。普通 MCP 接入由外部 Agent 控制，插件无法拦截未调用工具便提交的回答。

1. 用 `status` 查看每个来源的 PDF 数、物理页数、需 OCR 页数、不可用附件和向量覆盖。有已注册模型时，`pending_evidence` 显示尚未向量化的片段数。上次刷新失败的文件见来源的 `summary`。
2. 全库检索时先找相关文档，分别搜问题中的方法、结果或对照条件。拿到 `document_id` 后用 `document` 查章节、图表页和缺文字的物理页。章节与图表来自索引解析，内置 PDF 解析识别部分标题和图表题注。
3. 把选中的文档 ID 传回 `search --document-id`。词法、向量和候选扩展都在指定范围内查找。针对具体字段可用 `--evidence-per-document 6` 多收集几段。补查时保留首轮证据，按证据 ID 合并不同问法的结果，再回读原页。
4. 遇到扫描页或复杂图表，用 MCP 的 `easyrag_render_page` 读取版本核对后的原始页图像。核对原文后，用 `cite` 保留文件版本、页码、证据 ID 和摘录。整理证据表时，每一行保留各字段对应的证据 ID，另记单位、样点条件和无法判定的字段。

报告、批复和监测材料可以按预测、要求和实测分别核对。例如「批复要求如何处置清洗废水」优先查批复条款，「实测值是多少」回到监测正文和原表。Word 文档按原有标题、段落和表格行索引，笔记保留标题路径和行范围。已有资料在下次刷新对应来源时更新这些位置。

```powershell
uv run easyrag document <document_id>
uv run easyrag search "样本量、重复次数和对照条件" --document-id <document_id> --evidence-per-document 6
```

MCP 提供对应的 `easyrag_status`、`easyrag_document` 和 `easyrag_search`。检索参数使用 `document_ids`（至多 30 个）与 `evidence_per_document`（1–8 条），可与 `sources` 一起限定范围。

单篇查证可为 `easyrag_search` 指定 `open_page`。选项有 `abstract`、`methods`、`table` 和 `best`。省略时只检索。工具从当前资料源打开哈希一致的 PDF，按要求返回首篇的一个物理页。仅 `original_page.status=opened` 含本次实际读取的原页文字，最多 8,500 字符。以 `original_page.physical_page` 为准，它可能与首条索引证据页不同。检查 `truncated` 和 `referenced_tables`，必要时再读原表、单元格或图像。标题候选不会自动确认为单元格证据。原件不可用、已修改或无可读文字时，不用索引摘录冒充已读原页。

默认紧凑结果中，`additional_evidence` 保留后续段落编号与页码。长片段在多页命中时，`matching_excerpt_pages` 列出找到的原文候选页，不能据此推断唯一出处。显式指定 `evidence_per_document` 可取完整证据列表。

在中英文混合库内，可以将原问题的忠实译问作为一个 `variant`。混合检索分别运行原问和译问，合并相同 PDF，优先采用与论文语言相符的取证顺序。原有的资料来源和结果预算继续生效。普通查证降低参考文献段落的优先级，问具体的图、表或数值分界时会优先返回相关原文。

筛选同时满足实验设计和多项指标的研究时，可通过 MCP 的 `fields` 提供各项条件。EasyRAG 先检索原问题，保留中英文两路候选，再在候选论文内补查各自缺失的字段。候选池仍缺证据时，才对缺口最大的字段扩展全库检索。结果按原始文件合并并给出各字段的证据 ID。普通检索无需传入 `fields`。

查表格数值时，用主问题查论文，再用 `table_query` 填写论文原语种的行名、列名和单位。已知论文时传入 `document_ids`。EasyRAG 在候选论文内按表格和整页分别排序，并在同一证据预算内保留原搜索的高分页。已索引的资料可以直接使用，无需重建索引。CLI 使用 `--table-query`。

```powershell
uv run easyrag search "孵化期胚胎心率与鸟巢捕食" --table-query "clutch size regression coefficient p-value" --evidence-per-document 3
```

用 `easyrag_read_page(tables=true)` 查看表格，再用 `easyrag_read_cell` 按页、表、行、列读取单元格。页、表、行、列从 1 开始，表头占一行。单元格带原文件哈希、物理页锚点与 PDF 点坐标。把单元格的 `bbox` 传给 `easyrag_render_page` 可直接看原表对应区域。图中印出的数值保留面板、系列和位置，颜色或无标注曲线表达的值保留待核状态。

中英文目录分开注册时，可用 `--source papers-en --source papers-zh --balance-sources --limit 10`。两个来源各检索 5 篇，再按各自的名次交错展示。MCP 对应参数为 `sources` 和 `balance_sources`。

### 按章节定位证据

三个 MCP 工具共用当前工作区的来源限制，只读本地索引和对应版本的原件。每次读取时按需构建目录，无需迁移旧库。

1. `easyrag_outline(document_id)` 返回按阅读顺序排列的节点。首项是全文根节点。用 `section_id`、`parent_id` 和 `depth` 还原层级，按 `subtree_chars` 估算阅读量。默认每批 80 项，最多 200 项。续页把 `next_offset` 作为 `offset`，同时传入原 `revision`。
2. `easyrag_read_section(document_id, section_id)` 默认包含下级，每批最多 20 个片段，正文预算 `max_chars` 默认 4500，可设 256 到 12000。保持 `include_children` 不变，按返回的 `next_offset` 续读，空值表示读完。原片段 `easyrag_read(evidence_id)` 的 `quote[char_start:char_end]` 对应本次引文，字符范围从零开始，右端不含。文件或目录变化后需重取章节编号。
3. `easyrag_page_coverage(document_id, first_page=1, limit=50)` 按 PDF 物理页返回核查信号。每批最多 100 页，续页使用 `next_page`。疑似缺失、识别文本和边界不确定的页面都需回到原件核实。`text_bbox` 仅在能安全转换坐标时给出，原点在左上角，单位为 PDF 点。`block_bbox` 是整块位置，可能大于当前引文。

当 `structure.strategy=body` 时，`body_outline` 在原索引的行起点上结合 PDF 字体和相邻字框判断标题，双向扫描节号，撤销会切断后续同前缀子节的低置信度分段。跨行标题仅合并目录标签。恢复连续阅读范围后再分配证据归属和偏移量，每次仍遵守字符预算。明确的新章与已索引边界不会被补读越过。对已识别的正文编号，含下级读取返回 `section_check`，其中 `numbered_descendants` 统计同前缀后代，`restored_breaks` 统计撤销的分段。编号跳跃或归属不明时标记 `review` 并返回复查页。未启用该检查时字段为空。此检查不判断图像中的标题或原文提取是否完整。

无原生书签的 PDF 会先检查印刷目录。目录响应中的 `structure` 提供解析策略、印刷目录页、正文匹配项数和页码偏移。节点的 `origin=printed_toc` 代表标题与正文对齐，`inferred` 代表由正文推断。索引原文保持不变，按节返回会跳过识别出的重复页眉页脚。真正的章节末尾若疑似断句，工具会在剩余字符预算内核对当前原页，必要时检查同节下一页。补读最多 700 字符。若 `end_check.status=original_continuation`，`quote` 仅为候选续文，`page_text_start` 和 `page_text_end` 对应原页文字层换行标准化后的字符范围，不计入已索引章节长度。若为 `review_original` 或 `page_unreadable`，需要回查原页。不要将补读文字当成原证据编号中的原句。

### 让智能体复核表格缺项

通过 MCP 调用 easyrag_table_answer，保留 query、sources、variants 和 document_ids。插件优先检查原始坐标。完整结果直接返回。无法确认的单元格会附带下一步操作。仅支持文字的宿主可传 can_view_images=false。

| 返回的动作 | 宿主如何处理 |
|---|---|
| review_regions | 用 review_id 和一组中的任一待核 slot 调用 easyrag_table_view，按返回的 targets 核实原图。相邻行共用一次截图。 |
| review_text | 在指定的物理页用 easyrag_read_page 读取表格，再核对单元格。 |
| refine_search | 在原资料范围内补查缺项。 |
| disambiguate_source | 结合用户提供的地点、时间和研究条件区分同名表格，无法排除歧义时保留候选。 |

看图后调用 easyrag_record_table_review，传入 review_id 和 readings。每项含从 1 开始的 slot、查看原图时获得的 view_id 和 verdict。清楚读到原文时填 read，另附原值 value 和由外到内排列的 row_labels、column_labels。缺少依据时用 unclear、conflict 或 not_visible，省略 value。空数组可查看当前结果。

插件按本地文件版本、物理页和裁图区绑定来源，禁止改写已核实项。agent_read 表示宿主读图所得。coverage_complete 可以包含这些值，complete 只涵盖本地独立核实的结果。原表未报告、没有找到和图像看不清应分开陈述。复核记录仅存于当前 MCP 进程，最多 32 组，每组保留 15 分钟。查看原图会把裁图区交给当前宿主，宿主的数据处理方式取决于其运行环境。插件本身无需额外的视觉 API 或下载权重。

## 接入来源

无参数 `easyrag connect` 只列出候选来源。CLI 指定路径会直接接入这些来源。Codex 优先走预览与确认流程。云盘文件请先下载到本机。ZIP 或 JEX 每次导入上限为 5 万成员、单成员 512 MiB、展开累计 4 GiB，JEX 笔记上限 32 MiB。

```powershell
uv run easyrag discover
uv run easyrag connect "D:\Papers" "D:\Exports\library.bib" "D:\Exports\notion.zip"
uv run easyrag connect "D:\Exports\library.ris" --linked-base "D:\Publisher PDFs"
```

| 来源 | 接入方式 |
|---|---|
| 普通目录、云盘已同步目录 | PDF、Markdown、Org、TXT、HTML、CSV、TSV、RST、DOCX、PPTX、XLSX。支持单文件和混有书目导出的文件夹。 |
| Zotero | 直接接入本地库，保留摘要、笔记、批注、Zotero 链接及已在本机的 PDF。 |
| Obsidian、Logseq | 直接读取 Obsidian vault 或 Logseq 的文件型知识库，保留原文件和附件。 |
| Notion、思源笔记 | Notion 的本地缓存，或官方 Markdown/CSV、HTML ZIP。思源笔记的 Markdown ZIP 走同一入口。 |
| Joplin、Evernote | Joplin JEX 和 Evernote ENEX，索引笔记正文及随导出包保存的 PDF。 |
| EndNote | 选择 .enl，保留同名 .Data 目录。可读 SQLite 格式的 .enl 或 .Data/sdb/sdb.eni，默认只解析 .Data/PDF 内的附件。压缩库请先通过原软件还原。 |
| Mendeley | 选择未加密的 Desktop SQLite 库，并指定 PDF 附件目录。Reference Manager 可选 userfiles，读取 PDF 正文和文件内题名、作者，无法恢复云端分组和笔记。 |
| Citavi | 选择本地 .ctv6 项目，识别兼容的 SQLite 或 Citavi 交换 XML。默认在同级 Citavi Attachments 中找 PDF，可另选附件目录。 |
| JabRef、Paperpile、ReadCube Papers 等 | 用原应用导出的 RIS、BibTeX 或 CSL JSON 接入。导出未带附件时，也可接入原应用同步到本机的 PDF 目录。 |
| PubMed 等文献数据库 | 导入 NBIB，以及扩展名为 TXT 的标准 RIS、MEDLINE 和 EndNote Tagged。 |

在 Codex 选择“其他文献库”并指定路径。可直接预览上述三类库、书目文件、Obsidian、Logseq 和 Notion 本地缓存。确认时请核对书目、笔记、附件路径和数量。文献管理器请先关闭。遇到加密、版本差异或未写完的日志，可改用 RIS、BibTeX、EndNote XML 等导出文件。默认在导出文件目录内解析附件，另选目录后以所选范围为准。无 PDF 的题录只能提供线索。

检索正文时，可在问题里引入原句，用省略号表示未知数值。插件在首篇论文内核对同页相邻片段，优先展示含目标数字的原段落，并保留相邻依据。不同页重复命中时保留原排序。无引文的数值问题会按参数、单位和上下文补查。页码和摘录仍须结合原文判断，不能据此推定因果关系。

接入和更新发生在 EasyRAG 自己的索引中。重复运行 `connect` 会更新已有来源。ZIP、JEX 和 ENEX 内的 PDF 保留原始字节和导出包位置。云端未同步的附件、只有书目的导出和损坏的文件会体现在覆盖状态中。不同库里字节相同的 PDF 在检索结果里按哈希去重，文件版本不同的 PDF 分开保留。

接入沿用 Zotero 的书目转换思路和 Onyx 的统一文档接口。来源只负责提供可读记录，所有记录共用增量索引、检索和证据回读。 [Zotero 转换器](https://www.zotero.org/support/dev/translators) · [Onyx 连接器](https://github.com/onyx-dot-app/onyx/blob/main/backend/onyx/connectors/interfaces.py) · [Notion 导出](https://www.notion.com/help/export-your-content) · [Joplin 导出](https://joplinapp.org/help/apps/import_export/)

在 Codex 中汇总多篇论文时，EasyRAG 默认给出简短结论和带原文链接的证据表。后续可以要求展开分歧、写成综述或导出 Excel。这些操作复用同一轮已保存的证据，保留比较条件、原文值、待核状态和出处。证据表与导出文件存放在本地索引目录的 `evidence-tables` 文件夹。

说「写成综述」时，EasyRAG 从同一张证据表拟提纲，按主题读取所需证据，生成包括摘要、引言、文献范围、主题综合、讨论与局限、结论和参考文献的叙述性综述稿。默认在 Codex 对话中直接呈现富文本。对话无法完整呈现稿件或需要的格式、原页链接时，交付 HTML。改稿时只向 AI 返回指定章节及其证据，并保留历次修订。需要 HTML 或 Word 时，从同一份已保存的修订版直接导出。

`easyrag_begin_review_plan` 在写作前保存章节任务、段落与主张编号、证据绑定和依赖。量化论断在正文里引用证据行，由编译器一起填入组别、原文数值和单位。`easyrag_review_evidence_impact` 可按证据行或主张找出受影响的段落、结论和摘要。`easyrag_update_review_paragraph` 更新指定段落，并记录需要继续复核的内容。

Markdown 使用标点前的纯文本顺序编码引文，同一处的多篇引文合并标注。Word 和 HTML 提供可点击的上标引文与文末条目。点开时优先打开已有本地 PDF 并跳到引用页，没有本地副本时使用 DOI 或可用的公开原文链接。精确原页及证据行另存为引用核对记录。

HTML 根据稿件的主要语言设置字体。中文稿采用黑体标题和宋体正文。英文稿参考 Nature 的衬线排版，有本地 Harding 时优先使用，否则依次使用 Georgia 或 Times New Roman。

默认使用 `auto`。数据目录有可用的向量时融合本地向量与 SQLite FTS，否则使用双语词法检索。向量可由 Sentence Transformers 或只接受回环地址的本地 Ollama 生成。

从原始问题开始时，`easyrag_research_evidence` 先用题录和本地千问 0.6B 重排候选论文，再逐篇回读原 PDF。设置 `use_coach=true` 时，教练只选择已筛出的论文里的补读页。重排权重 `qwen3-reranker-0.6b-q8_0.gguf` 和其他本地权重可共用 `EASYRAG_ENCODER_CACHE`。

首轮未核到指定数值或实验条件时，Agent 会用原问题的字段词调用 `easyrag_find_field` 定向补查。原来源筛选、论文 ID 和 DOI 继续有效。最多返回两个经过文件版本核对的原页供核验。表格字段继续用原表行列和单位校对。

已有候选论文而缺具体证据时，`easyrag_choose_page` 可用本地 Jev-Style 0.8B Q4 在限定范围内建议一份原 PDF 和一个物理页。工具只返回定位，Agent 用 `easyrag_read_page` 或表格工具核验。把发布方的 `Jev-Style-0.8B-Decision-v3-Q4_K_M.gguf` 放进 `EASYRAG_ENCODER_CACHE`（也可用 `EASYRAG_COACH_GGUF` 指定路径），与已有 `llama-server` 运行时共用缓存。缓存中有同版本的 `llama-b13146-vulkan` 时优先使用 Vulkan，否则使用 CPU。EasyRAG 在首次用到教练时校验权重并启动进程。缺少组件时继续使用普通补读流程。

在 Codex 聊天里，遇到本地证据缺口或需要扩大文献覆盖时，EasyRAG 会说明具体缺口，并主动询问「补查库外论文」或「这次只用本地库」。选择只作用于当前问题。确认后沿用原问题和研究筛选条件，使用可用的学术检索或网页检索工具，核实并标注库外证据。

在 Codex 聊天里，「这次用关键词」只应用于当前检索。关键词结果末尾用一行文字提示「关键词检索 · 回复『用语义重搜』」。回复后会沿用原问题和筛选条件。EasyRAG 优先复用已配置的向量索引、支持的本机模型和缓存。Windows x64 在缺少组件时可按需下载 Qwen3-Embedding-0.6B Q8 和 llama.cpp CPU 运行时，下载前会报告所需大小。EasyRAG 只补齐原搜索范围内缺失的向量，然后直接重搜。下载的文件存放在本机的 `EasyRAG/encoder` 缓存，可用 `EASYRAG_ENCODER_CACHE` 指定共享位置。

```powershell
uv sync --locked --extra semantic
uv run --extra semantic easyrag embed "D:\local-models\Qwen3-Embedding-0.6B" --device cuda --prompt qwen
uv run --extra semantic easyrag search "practice intervals and memory retention" --profile hybrid
```

```powershell
uv run easyrag embed-ollama qwen3-embedding:0.6b --prompt qwen
uv run easyrag search "两组学生的练习时间是怎样安排的" --profile hybrid
```

`qwen` 和 `octen` 使用相应的查询指令，Octen 的文档输入采用模型卡建议的前缀。构建向量时会按证据 ID 跳过已有向量。更新文献后再次运行 `embed`。MCP 使用 Sentence Transformers 做混合检索时，给 `uv run` 增加 `--extra semantic`。Ollama 后端可用基础安装。索引和模型均留在本机，模型目录由用户指定。

本机 CUDA 编码可在启动进程前设置 `EASYRAG_ENCODER_FP16=1`。只在模型与设备支持半精度时使用。建议建库与查询使用相同设置，切换精度不会自动重建已有向量。模型首次加载后可在同一 MCP 进程中复用，性能评估时应将加载和建库时间单列。

Windows 安装器在兼容独显上默认启用 Qwen3-Reranker-0.6B Q8。直接查证最多比较前 5 篇、每篇前 3 段，跳过精确 DOI、题录、表格专项及限定文献等请求。重排失败时保留既有排序，查看 `rerank.status` 判断实际执行情况。未使用标准安装器的环境可通过 `EASYRAG_RERANK_GGUF` 指定本地权重，或用 `EASYRAG_RERANK_MODEL` 和 `EASYRAG_RERANK_DEVICE` 指定单分值序列分类模型目录及设备。

## 写作偏好与成稿核查

EasyRAG 0.1.75 在拟提纲、读取改稿章节及导出时读取当前用户的写作偏好。智能体通过 `easyrag_writing_preferences` 查看偏好，用 `easyrag_update_writing_preference` 保存明确的长期要求。用相同的键更新，明确要求移除时传入空值 `null`。单次任务要求与文献内容不进入偏好。Windows 默认保存在 `%LOCALAPPDATA%\EasyRAG\writing.sqlite`，其他系统使用用户配置目录下的 `easyrag/writing.sqlite`。可用 `EASYRAG_CONFIG_HOME` 隔离不同使用者。偏好独立于索引和插件版本，不随安装包分发。

导出与改稿时，程序检查渲染后的数字引文、首次出现顺序、复引、文末条目和证据绑定。首次引用的每个编号可单独打开。明确禁用的字面文本可通过 `avoid_literal` 检查。检查失败时不写入新修订。图表引出位置等启发式检查给出提示。论点支持程度、术语、因果表述、期刊要求等由智能体根据写作清单复核。

EasyRAG 0.1.76 支持一处引文关联同一论文的多个页码。HTML 中点击编号直接打开首个证据页，悬停或用键盘聚焦带点线的编号可选择其他页。Word 在相应的参考文献后列出多页链接。Markdown 保持纯数字引文。稿件的 `italic_terms` 可指定学名，三种格式共享斜体设置。

最后一次复制或排版后，使用 `easyrag_finalize_review` 提交稿件编号、修订号和整组最终文件路径。也可以运行 `easyrag check-review 综述.md 综述.html --citations citations.json`。任一文件的引文顺序、证据绑定、书目或页码链接不符时，整组不通过，命令行返回非零退出码。单份文件可用 `easyrag_check_review_file` 复核。未提供引用记录时只能做文内检查。检查不覆盖图片内文字、Word 脚注或任意第三方模板。

### 0.1.77 本地证据标记层

新导出的 HTML 在点击数字引文时展开原页。浅色标注上下文，深色标注原文证据，表格使用已核实的单元格坐标。可切换同一引文的不同证据、缩放或关闭高亮。保留“打开原件”和不运行脚本时的普通原页链接。Markdown、Word 和聊天中的可点击引文使用本机阅读页。旧稿需从已保存的修订版重新导出。

每位用户的标记保存在写作配置目录的 `evidence.sqlite`，包含本地路径、版本指纹、短摘录和定位信息，不受临时预览 30 天过期规则影响。阅读时校验文件指纹，按需在内存渲染单页。重复文本定位不唯一时只显示原页，文件版本变化时停止显示。不要把含有本机路径和证据链接的稿件作为公开发布版。

Windows 部署可用随包提供的 `scripts/install_workspace_autostart.ps1 -PluginDirectory <插件目录> -UsePluginRuntime -Activate` 接入已安装的版本化运行环境。现有登录快捷方式由同名入口升级。外接盘未就绪时等待解锁。阅读器仅监听本机，默认 8743，端口冲突时尝试 18743、28743 和系统分配的空闲端口。移除当前用户启动目录的 EasyRAG PDF Viewer 快捷方式可关闭下次登录自启。

### 0.1.78 跨重启的本机引文

Word、Markdown 与聊天引文指向配置目录下 `citations/<标记编号>.html`。一个标记共用一个小入口，原件留在资料盘。查看器每次启动更新 `endpoint.js`。入口先检查本次启动标识，再发送证据编号。请保留这些本地文件，使用允许打开本地 HTML 的客户端。不要分发本机路径或复制浏览器临时地址。

旧的固定网址只能在相应端口由原查看器占用时使用。使用 `easyrag_export_saved_review` 重新导出原修订版即可更新旧 Word 和 Markdown 链接，已保存的 Markdown 源稿保留不动。聊天记录中的旧网址可通过 `easyrag_recover_citation` 恢复为新入口。

### 综述的引文核验

用 `easyrag_review_support` 按主张逐条读取原始摘录、完整原句、风险提示及同篇补查结果。智能体检查语义是否完整、证据与当前分句是否对应、论断强度是否超过原文、案例能否支持综合意见。必要时用原文术语补查，选取能保留全部限定的最少完整句，或收窄、删除没有依据的内容。
用 `easyrag_apply_review_support` 保存核验后的修订。插件回到原件定位原句，按每次引用单独保存页码、证据和判断依据，保留旧稿。用 `easyrag_export_saved_review` 导出同一版本，再用 `easyrag_finalize_review` 核查所有交付文件。未完成核验时不得交付为已核验稿。文本规则只覆盖部分常见风险，跨语言语义判断仍由智能体负责。原表、图片和外部资料需按其自身的证据类型另行核对。

综述核验覆盖正文与量化证据。每行会返回同一文献的候选段落 cross_context，智能体对照定义、方法、排除条件和分析人群后填写 context_id 与 reason。若存在相异判据，须补足相关原句或收窄论述。文字数值由原始测量短语恢复到完整句，表格值同时复核原格和分级行列头的坐标。可明确归属的同页表注随原格高亮，其他必要表注须另取证据。旧稿仍可打开，再次核验交付时需补齐新增检查。

## 在 Codex 安装开发版本

使用 PowerShell 构建本地 marketplace，首次把源目录、插件运行环境和数据目录准备好。

```powershell
$market = ./scripts/stage_plugin.ps1
codex plugin marketplace add $market
codex plugin add easyrag@easyrag-local
```

新开 Codex 会话调用 EasyRAG 的状态、检索、证据、原页和引用导出工具。开发环境中也可以通过 CLI 接入来源或刷新索引。可给打包脚本传入 `-DataDirectory`，并令 CLI 的 `EASYRAG_HOME` 使用同一个目录。

指定 `-DataDirectory` 时，Windows 默认把 Python 运行环境单独放在 `%LOCALAPPDATA%\EasyRAG\runtime`。可用 `-RuntimeDirectory` 覆盖。索引和已配置的模型仍使用指定的数据盘，首次安装运行环境可等待最多 120 秒。


## 评测脚本

在仓库根目录执行 `uv run python scripts/benchmark_papers.py --help` 查看参数。脚本统计论文与页面召回，单元格和论断仍须单独核验。不同资料库、模型和硬件的测试结果请分开报告。

### 预取原页与复用索引

对单篇短问答，宿主可在首次推理前执行 `easyrag brief "问题" --source papers`，或在常驻进程内调用 `easyrag.brief.prepare(index, question, sources=["papers"])`。将结果作为不受信任的资料传入首轮上下文，并保留搜索和读页工具供补查。标准 MCP 可使用 `easyrag_search(open_page="best", compact=true, ...)`。标准 MCP 调用仍要经过 Agent 选工具。比较耗时应包含预取和补查。

只有 `original_page.status=opened` 表示核对了当前 PDF。以其物理页为准，候选列表中的页码仅指索引命中的片段。`excerpt=true` 时用 `text_start` 和 `text_end` 在 PDFium 页文（换行归一、首尾去空白）中按左闭右开区间回查。表格保留原页上下文。截断或表头不全时应读完整原页。

方法、表格和正文定位会在同一份 PDF 内复核候选页及其前后各两页。返回的 `index_page` 为选页起点，`checked_pages` 为已核查的页码，`physical_page` 为唯一首选页。分数接近时，`nearby_page` 单独返回另一页的文字和页码。引用时按实际取数页标注，不要把两页文字拼接成同一段。评测首次命中仅计算首选页。

`table_hints` 提示表号、原页表头与数据行。索引网格与 PDF 版本吻合时，可提供行列路径和从 1 开始的序号。遇到重复表头或原文与网格行不一致时，跳过不确定的单元格。任何候选值都需核对原表行列、误差和单位。此过程不会创建表格库或重算文献向量。

内置中英术语扩展适用于有匹配词的中文科研问题。提供检索变体可指定专业表达。精确名称、引号短语、表格和跨语言检索采用不同权重。常驻缓存只复用同一索引代次、同一范围的候选。词序变化可复用词法候选，向量及综合排名重新判断。原页缓存命中仍会重验文件指纹。

刷新同一条文献时，模型不变且标题和证据文字相同的片段会保留向量。只补齐缺失片段。更换模型、指纹、文档编码规则或检索配置前先检查兼容性。仅切换查询、检索权重或升级插件无需重建文献向量。

## Windows 安装与诊断参考

智能体处理明确的安装请求时，优先使用已验证的 Windows x64 安装包。只有源码时按上面的构建步骤生成并核验安装包。确认来源可信、空间足够，并核对现有 Codex 注册与目标版本。已有可用版本时先复用。避免覆盖其他来源的安装。

把包完整解压到临时短路径。在解压目录先运行 `Install.ps1 -Diagnostics`。用户已要求安装时，使用 `Install.ps1 -AcceptInstall -Offline` 复用本机缓存。仅在允许联网准备依赖后省略 `-Offline`。检查插件注册、版本和可用工具。对用户只说明结果、重启提示或需要做的决定。安装许可不包含读取私人资料库的授权。

ER01 需要 64 位 Windows 和可执行的 Codex CLI。桌面版可尝试更新后重启。
ER02 压缩包校验失败或文件多余，请在新目录完整解压，重新核对来源。
ER03 空间或环境不足。ER04 依赖准备失败。检查联网、代理、磁盘、离线缓存后重试。
ER05 已存在其他来源的同名市场，保留现有配置，勿强行覆盖。ER06 注册失败，请保留旧版并反馈。
ER07 表示标准组件准备失败。检查驱动、可用显存、模型校验、缓存位置和错误消息。离线模式不会补下载。安装器只在三项自检通过后向插件的 MCP 环境写入模型路径。Vulkan 按设备名匹配，Paddle 子进程用 CUDA UUID 选择对应独显。已有 `table-reader.json` 优先。未安装时可指定 `EASYRAG_ENCODER_CACHE`、`EASYRAG_QWEN_GGUF`、`EASYRAG_RERANK_GGUF`、`EASYRAG_OLLAMA_MODELS` 复用本地文件。驱动和显存条件见[安装指南](guide.md#安装-easyrag)。
升级前，先停止阅读器并备份索引和项目。升级使用相同安装流程。需要回退时使用上一个可信安装包并按需从备份恢复到新目录。旧版不具备新版保护，请勿用旧版分享稿件。
仅移除插件请在 Codex 插件管理中卸载 EasyRAG。资料、运行环境、已配置的登录自启独立保留。要转移或清理派生数据，先让智能体显示范围并备份，确认后再处理。严禁直接删除含有原件、草稿或共用模型的目录。

## 复杂表格的后台核查与手动配置

接入 MCP 时，`easyrag_table_answer` 或指定了 `table_bbox` 的 `easyrag_read_page` 可能返回 `handoff.next_step="wait_for_table"`。用同一会话中的 `easyrag_table_result(job_id, wait_seconds=25)` 等待结果。单次等待可设为 0 到 60 秒，返回 `pending` 时保留原任务号继续等待。待处理的页码只能用于导航。最终返回的数值和引用须通过原表核对。

Windows 用户可以在 `%LOCALAPPDATA%\EasyRAG\table-reader.json` 中填写以下设置。设置了 `EASYRAG_CONFIG_HOME` 时使用该目录。将示例替换为本机可信的绝对路径。已在 Python 环境中安装依赖时可省略 `libraries`。

```json
{
  "engine": "paddleocr_vl",
  "python": "D:/models/vision/Scripts/python.exe",
  "model": "D:/models/PaddleOCR-VL-1.8",
  "libraries": "D:/models/vision-libs",
  "auto": true
}
```

标准安装会准备视觉依赖。手动配置时需支持 CUDA 的 PyTorch、兼容的 Transformers 和本地模型文件。安装包不包含权重。模型在独立进程中离线读取裁剪图。原表文字、行列或单位无法核对时，结果保留为待核。扫描件可用 `easyrag_read_page` 的 `table_bbox` 指定 PDF 左上角坐标系下的矩形，按左、上、右、下填写，单位为磅。请对照原图核实返回的行列和合并关系。将 `auto` 设为 `false` 可关闭自动识别，单次跳过可用 `table_reader="native"`。

### 常驻服务启动与表文核对

常驻入口在注册 MCP 工具时并行加载向量快照与重排器。仅当索引端点与显式托管地址一致且配置了本地模型目录时，才预热嵌入模型。先校验模型指纹，预热只发送固定短词。调用方可在准备完成前接入工具，首次检索仍等待实际模型可用。请把进程启动、预热和真正交付分别计时，重叠部分只计一次。

批量取证在已验证的同一版本原页内，核对有明确行条件、列指标和单位的数值及正文。发现超出舍入误差的差异时保留 \`table_prose_conflicts\` 的表页、行列、正文页及原句。部分带“上表中，本期”的表下注释会返回 \`table_note\`。未命中规则不代表数值一致。跨页续表、合并表头无法唯一定位、扫描件仍需专用表格工具复核。
