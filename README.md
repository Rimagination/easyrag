<div align="center" id="中文">

<img src="assets/readme/easyrag.svg" alt="翠鸟衔着金黄色书签" width="76" height="76">

# EasyRAG

**一句话查文献，点开引文核对原页。**

<p>
  <a href="#local-qa"><img src="assets/readme/search.svg" alt="Search · Local-first" width="106"></a>
  <a href="docs/guide.md#安装-easyrag"><img src="assets/readme/platform.svg" alt="Codex · Windows x64" width="125"></a>
  <a href="LICENSE"><img src="assets/readme/license.svg" alt="License · MIT" width="82"></a>
</p>

[插件简介](#overview) · [核心特性](#features) · [快速开始](#get-started) · [进阶使用](#advanced)<br>
[使用指南](docs/guide.md) · [English](README.en.md)

</div>

<a id="overview"></a>

## <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/section-01-overview-dark.webp"><img src="assets/readme/section-01-overview.webp" width="100%" alt="01 插件简介"></picture>

EasyRAG 是一款面向 AI Agent 的开源本地文献检索插件。把论文、报告和笔记接入一次，以后就能在对话里查资料、核对数据、比较研究结论。回答中的引文可以带你回到原文。

**可以配合云端 Agent 使用，也可以在本机完成问答。** 处理敏感资料时，先了解[两种方式如何使用你的资料](#local-qa)。

<a id="sources"></a>

### 1. 支持的资料与客户端

- **能查哪些资料？** 支持本地文件夹、Zotero、EndNote、Mendeley、Citavi、Obsidian 和 Logseq 等，可查 PDF、DOCX、XLSX、PPTX 和 Markdown。
- **能用哪个 Agent？** 已验证 Codex 在 Windows x64 上的安装流程。其他能启动本地 MCP 服务的 Agent 可按各自的方式接入，工具调用和引文展示取决于客户端。

<a id="examples"></a>

### 2. 在 AI Agent 里这样问

- **读论文**　用 EasyRAG 查我的文献库，间隔练习对背单词和解数学题同样有效吗？
- **做报告**　用 EasyRAG 对照这两年的调查报告，看看结果能不能直接比较。
- **写综述**　用 EasyRAG 查查，我收藏的哪些研究和这段话的结论相反？

复制一句发给 Agent 就可以。已核实的关键结论和数字默认附有引文。下图以第一问为例，点击回答里的第 4 条引文，就能对照论文表 2 中高亮的那一行。

[![示例回答对照了五篇论文。右侧高亮显示第 4 篇论文表 2 中的比较行，p = 0.909。点击放大。](assets/readme/citation.png)](assets/readme/citation.png)

<p align="center"><sub><a href="docs/benchmarks.md#五篇论文的证据对照">5 篇论文 · 10 处证据 · 逐页核对</a>　右图为 <a href="https://doi.org/10.3389/fpsyg.2020.00811">Ebersbach &amp; Barzagar Nazari (2020)</a> 表 2 局部（CC BY，已加高亮）。</sub></p>

<a id="features"></a>

## <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/section-02-features-dark.webp"><img src="assets/readme/section-02-features.webp" width="100%" alt="02 核心特性"></picture>

### 1. 从找资料到写成稿

| 你在做的事 | EasyRAG 能帮你做什么 |
| --- | --- |
| 找回文献 | 只记得一个概念、实验条件或大致结论，也可以结合关键词和语义检索，在论文、报告和笔记中找相关段落。 |
| 核对数据 | 从引文回到 PDF 原页，核对组别、单位和表注。遇到跨页表格时对照相邻页，复杂表格可以[在后台识别](docs/benchmarks.md#table-timing)。 |
| 比较研究 | 把不同论文的样本、方法、对照组和测量时间放在一起，找出哪些结果可以直接比较。 |
| 整理访谈 | 按主题归纳观点，保留原话和出处，方便回看上下文、寻找反例。 |
| 撰写综述 | 把证据整理成表，检查草稿中哪些说法超出了原文支持的范围，导出 Word、Markdown 或 HTML。 |

<a id="local-qa"></a>

### 2. 本地问答与云端问答

**资料需要保留在本机时**，可以让本地 Agent 调用 EasyRAG 检索和核查原文，再由本机模型作答。这样，未发表的研究、访谈原话和内部报告都可以在自己的电脑上处理。需要单独配置本地 Agent 和答题模型，并检查云端回退、日志与同步设置。[本地接入与隐私检查](docs/guide.md#用本地-agent-查文献)

**使用云端 Agent 时**，先在本机筛选相关段落和原页，再交给模型分析。索引和高亮保存在本机。问题、摘录、文件路径或页图可能发给模型服务商。库外检索和模型下载需经你确认。

<a id="why-easyrag"></a>

### 3. 检索效果与模型用量

我们从同一个包含 **308 份 PDF** 的文献库中抽取中英文论文，分别考查摘要、方法、正文和表格中的数据查找。下表汇总了多个开发版本的记录。

| 评测内容 | 结果 |
| --- | --- |
| [原页核查](docs/benchmarks.md#page-coverage) | 5 批共 80 题，**58 题**首次就找对原页。允许核对相邻页和补查后，**79 题**的文献、页码和两个数值全部正确。 |
| [云端耗时](docs/benchmarks.md#agent-comparison) | 16 道配对题中 **15 题更快**，平均每题从 **40.21 秒降至 16.09 秒**，缩短 **60.0%**。两组都答对了 16 题。 |
| [云端用量](docs/benchmarks.md#agent-comparison) | 同一组题中 **14 题**用量更低。OpenAI 总 Token 减少 **46.2%**，仅计未缓存输入和输出时减少 **25.5%**。 |
| [本地模型输入](docs/benchmarks.md#local-agent) | Qwen3.5 4B 先检索再作答，比逐段阅读指定论文少用 **72.4%** 的答题输入 Token。两组均有 **23/32** 题通过严格核查。 |

云端时间含预取原页，Token 降幅不能直接折算成订阅费用。

<details>
<summary>评测范围、题目重合情况与复测方法</summary>

云端对照使用已有索引。16 道配对题和 32 道本地题均来自上述 80 题。云端和本地用量分开统计。这些结果只衡量查数任务，无法据此推算综述质量。

[查看分题型结果与测试条件](docs/benchmarks.md) · [用自己的资料做对照](docs/benchmarks.md#如何用自己的资料做评测)

</details>

<a id="get-started"></a>

## <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/section-03-quick-start-dark.webp"><img src="assets/readme/section-03-quick-start.webp" width="100%" alt="03 快速开始"></picture>

### 1. 选择问答方式

资料需要留在本机时，先按[本地 Agent 接入指南](docs/guide.md#用本地-agent-查文献)配置答题模型，用示例库验证。使用云端 Agent 时，请先确认资料允许发送给模型服务商。

### 2. 安装 EasyRAG

在 Codex 中打开 EasyRAG 项目，或从[最新版本](https://github.com/Rimagination/easyrag/releases/latest)下载 Windows x64 安装包和同名的 `.sha256` 校验文件，然后发送这句话。

> 请帮我安装 EasyRAG，优先复用本机组件，联网前问我，装好后检查能否使用。

<details>
<summary>电脑要求、下载量和其他 Agent 的接入方式</summary>

兼容的 NVIDIA 独显可运行本地向量检索、重排和表格识别。没有兼容独显也能查关键词，还可以用 CPU 做语义检索。安装插件不会自动把云端对话切到本地。

[安装步骤与其他 Agent 接入](docs/guide.md#安装-easyrag) · [下载量和硬件要求](docs/guide.md#下载量和硬件要求)

</details>

### 3. 提问并选择资料

新建对话，直接发送下面这句话。首次使用时确认要查的[文件夹或文献库](docs/guide.md#接入知识库)，Agent 会接着回答，以后复用已有索引。

> 用 EasyRAG 查我的文献库，城市公园越大，鸟类物种就一定越多吗？

### 4. 核对答案

点开一条引文，看看研究比较了哪些公园，统计的是鸟类物种数还是鸟的个体数。手边没有合适的论文，也可以[用自带的示例资料试一次](docs/guide.md#试用示例资料)。

<a id="choose-path"></a>

<a id="advanced"></a>

## <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/section-04-advanced-dark.webp"><img src="assets/readme/section-04-advanced.webp" width="100%" alt="04 进阶使用"></picture>

### 1. 围绕同一个问题接着问

问完城市公园和鸟类的问题后，可以在同一段对话里一步步缩小范围，最后写成综述。

1. **找反例**　用 EasyRAG 找找，哪些小公园的鸟类物种反而更多？
2. **筛选研究**　用 EasyRAG 筛出繁殖季做过实地调查的研究。
3. **整理数据**　用 EasyRAG 把公园面积、调查次数和鸟类物种数列成表。
4. **解释差异**　用 EasyRAG 比较一下，考虑植被结构和公园连通性后，结论变了吗？
5. **写成综述**　用 EasyRAG 把这些发现写成一段讨论，导出 Word。

### 2. 换个任务，直接这样问

| 想做什么 | 一句话示例 |
| --- | --- |
| 找回一篇论文 | 用 EasyRAG 帮我找那篇用录音识别城市鸟类的论文。 |
| 追查数字 | 用 EasyRAG 核对一下，这份问卷的回收率按发出份数还是送达份数算？ |
| [对照两版报告](docs/benchmarks.md#两版生物多样性报告的对照) | 用 EasyRAG 对照两版《地球生命力报告》，为什么截止年份不同却都写下降 73%？ |
| 查跨页表格 | 用 EasyRAG 把表 5 和续表里的对照组数据合成一张表。 |

<details>
<summary>更多示例 · 实验设计、核对措辞、访谈和审稿</summary>

| 想做什么 | 一句话示例 |
| --- | --- |
| 比较实验设计 | 用 EasyRAG 比较这几篇记忆实验，分别隔了多久才测验？ |
| 核对措辞 | 用 EasyRAG 核对这篇研究，我能把“相关”改成“导致”吗？ |
| 整理访谈 | 用 EasyRAG 查访谈笔记，哪些人觉得续费太贵？他们的原话是什么？ |
| 检查草稿 | 用 EasyRAG 对照参考文献，找出这段讨论里证据最薄弱的一句话。 |

</details>

[按工具选提示词](docs/guide.md#按工具选提示词) · [写作与核验](docs/guide.md#写作偏好与成稿核查)

<a id="docs"></a>

---

[连接与排障](docs/guide.md#更新与排障) · [更新记录](CHANGELOG.md) · [MIT 许可](LICENSE) · [第三方说明](THIRD_PARTY.md)

## 作者名片

<p align="center">
  <a href="assets/readme/author-card.webp"><img src="assets/readme/author-card.webp" width="800" alt="川柏同学的名片，含 GitHub Rimagination 和微信二维码"></a>
</p>

## Star History

<details>
<summary>查看 EasyRAG 的 GitHub Star 变化</summary>

<p align="center">
  <a href="https://www.star-history.com/?repos=Rimagination%2Feasyrag&amp;type=date&amp;legend=top-left">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=Rimagination%2Feasyrag&amp;type=date&amp;legend=top-left&amp;theme=dark">
      <img src="https://api.star-history.com/svg?repos=Rimagination%2Feasyrag&amp;type=date&amp;legend=top-left" alt="EasyRAG · GitHub Star History" width="720">
    </picture>
  </a>
</p>

</details>

[查看交互版 Star History](https://www.star-history.com/?repos=Rimagination%2Feasyrag&type=date&legend=top-left)
