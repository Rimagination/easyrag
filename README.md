<div align="center" id="中文">

<img src="assets/readme/easyrag.svg" alt="翠鸟衔着金黄色书签" width="76" height="76">

# EasyRAG

**简体中文** · [English](./README.en.md)

**用 AI 助手检索 Zotero、EndNote、Obsidian 和本地文件夹，点开引文核对 PDF 原页。**

<p>
  <a href="#local-qa"><img src="assets/readme/search.svg" alt="Search · Local-first" width="106"></a>
  <a href="docs/guide.md#安装-easyrag"><img src="assets/readme/platform.svg" alt="Codex · Windows x64" width="125"></a>
  <a href="LICENSE"><img src="assets/readme/license.svg" alt="License · MIT" width="82"></a>
</p>

[快速开始](#get-started) · [插件简介](#overview) · [核心特性](#features) · [进阶使用](#advanced)<br>
[使用指南](docs/guide.md) · [技术路线](#approach)

</div>

**第一次使用？** [先安装 EasyRAG](#get-started)，选两篇熟悉的文献，把下面这句话发给助手。

```text
对比两篇论文的样本量和纳入标准。每个数字都给出 PDF 页码，原文没有交代的地方标为“未报告”。
```

点开一条引文，把数字与 PDF 原页对照。没有现成论文时，可以[试用示例资料](docs/guide.md#试用示例资料)。

<a id="overview"></a>

## <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/section-01-overview-dark.webp"><img src="assets/readme/section-01-overview.webp" width="100%" alt="01 插件简介"></picture>

EasyRAG 是一款面向本地文献库的开源 **Agentic RAG** 插件。论文、报告和笔记只需接入一次，换个对话也能继续查。

你的 AI 助手（Agent）根据问题决定怎么查、读哪些章节、证据不足时还要补查什么。EasyRAG 在本机检索、核对原文，并提供直达原页的引文。

<a id="sources"></a>

### 1. 支持的资料与客户端

可接入文件夹、Zotero、EndNote、Obsidian 等。已在 **Windows x64 + Codex** 上验证安装。[其他客户端通过 MCP 接入](docs/guide.md#通过本地-mcp-接入)

<a id="examples"></a>

### 2. 在 AI 助手里这样问

> 用 EasyRAG 查我的文献库，间隔练习对背单词和解数学题同样有效吗？

点击第 4 条引文，右侧就会高亮显示原论文表 2 中对应的一行。

[![示例回答对照了五篇论文。右侧高亮显示第 4 篇论文表 2 中的比较行，p = 0.909。点击放大。](assets/readme/citation.png)](assets/readme/citation.png)

<p align="center"><sub><a href="docs/benchmarks.md#五篇论文的证据对照">5 篇论文 · 10 处证据 · 逐页核对</a>　右图为 <a href="https://doi.org/10.3389/fpsyg.2020.00811">Ebersbach &amp; Barzagar Nazari (2020)</a> 表 2 局部（CC BY，已加高亮）。</sub></p>

<a id="section-reading"></a>

### 3. 让 Agent 自己看目录、选章节

> 用 EasyRAG 接着查第 4 篇论文。先看目录，选出相关章节读一读。两次练习隔了多久？练习结束后又过了多久才测验？请附上原文和页码。

**Materials and Methods** 下的 4 个小节都从第 3 页开始。要查实验的时间安排，Agent 选读了 **Design**。第一句话就给出了两个时间间隔。

<a href="assets/readme/section-read.png">
  <picture>
    <source media="(max-width: 640px)" srcset="assets/readme/section-read-mobile.png">
    <img src="assets/readme/section-read.png" width="100%" alt="Agent 从目录中选读 Design。第 3 页原文显示，两次练习无间隔或相隔 1 天、11 天，测验在最后一次练习的 1 周或 5 周后进行。点击放大。">
  </picture>
</a>

<p align="center"><sub>EasyRAG 0.2.0 本机 MCP 返回结果，节选排版后截图 · <a href="https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2020.00811/pdf#page=3">Ebersbach &amp; Barzagar Nazari (2020)，第 3 页</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>，原页已裁剪并加高亮。</sub></p>

<a id="features"></a>

## <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/section-02-features-dark.webp"><img src="assets/readme/section-02-features.webp" width="100%" alt="02 核心特性"></picture>

### 1. 从找资料到写成稿

- **查原文**　用关键词或语义搜索。记不清标题，也能按研究方法、指标或结论找论文。
- **按节阅读**　优先保留 PDF 书签层级。没有书签时，结合印刷目录、正文标题和编号恢复目录。Agent 可以[只读本节或连同子节一起读](docs/guide.md#让-agent-看目录选章节)，遇到疑似缺页或断句再核对原页。
- **比较研究**　[跨篇核对指标](docs/guide.md#比较几篇研究里的同一项指标)。可单独补查缺项，遇到矛盾时保留两处引文。
- **写综述**　把证据整理成表，导出 Word、Markdown 或 HTML。下次对话还能[复查已保存的结论](docs/guide.md#跨对话积累研究结论)。

<a id="local-qa"></a>

### 2. 本地问答与云端问答

检索在本机完成。云端助手可能把问题、摘录、路径或页图发给模型服务商。敏感资料请先[配置本地问答并检查隐私设置](docs/guide.md#用本地-agent-查文献)。

<a id="why-easyrag"></a>
<a id="approach"></a>

### 3. 技术路线

**把能复用的工作留在本地，把需要判断的原文交给模型，让每个关键结论都能回到出处。**

<a href="assets/readme/route.webp">
  <picture>
    <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="assets/readme/route-mobile-dark.webp">
    <source media="(max-width: 640px)" srcset="assets/readme/route-mobile.webp">
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/route-dark.webp">
    <img src="assets/readme/route.webp" width="100%" alt="EasyRAG 的 Agentic RAG 流程。Agent 根据问题选择按节阅读、按 DOI 或页码定位、混合检索或多篇对照。EasyRAG 在本机检索并核对原文和图表。Agent 针对缺项补查，引用原页作答，资料更新后可复核已保存的结论。点击放大。">
  </picture>
</a>

<a id="get-started"></a>

## <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/section-03-quick-start-dark.webp"><img src="assets/readme/section-03-quick-start.webp" width="100%" alt="03 快速开始"></picture>

### 1. 安装 EasyRAG

在 Codex 中打开项目，或把 [Windows 安装包和校验文件](https://github.com/Rimagination/easyrag/releases/latest)交给 Codex，发送下面这句话。

> 请安装 EasyRAG，先核对来源和校验信息，复用已有组件，联网前问我，装好后检查能否使用。

[安装指南](docs/guide.md#在-codex-中安装) · [硬件与下载量](docs/guide.md#下载量和硬件要求)

### 2. 选择资料并提问

重启 Codex，在新对话中提问，按提示选择[文献库](docs/guide.md#接入知识库)。没有论文也能[用示例库试问](docs/guide.md#试用示例资料)。

> 用 EasyRAG 查我的文献库，城市公园越大，鸟类物种就一定越多吗？

### 3. 核对答案

点开引文，看看论文统计的是鸟类**物种数**还是**个体数**。

<a id="choose-path"></a>

<a id="advanced"></a>

## <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/section-04-advanced-dark.webp"><img src="assets/readme/section-04-advanced.webp" width="100%" alt="04 进阶使用"></picture>

### 输入与证据核对

| 想解决的问题 | 拿到答案后怎么核对 |
| --- | --- |
| 这个数出自哪篇论文？ | 点开引文，回到原页核实单位、分母和表注。 |
| 两篇论文为什么结论不同？ | 对照样本筛选、指标定义和研究时段。原文没交代的差异留作待核实项。 |

### 1. 围绕同一个问题接着问

- 用 EasyRAG 找找，哪些小公园的鸟类物种反而更多？
- 用 EasyRAG 把公园面积、调查次数和鸟类物种数列成表。
- 用 EasyRAG 把这些发现写成一段讨论，导出 Word。

### 2. 换个任务

<details>
<summary>比较论文、查跨页表格、核对草稿</summary>

- 用 EasyRAG 对照这三篇论文，分别列出入组人数和完成随访的人数。
- 用 EasyRAG 把表 5 和续表里的对照组数据合并。
- 用 EasyRAG 对照参考文献，找出这段讨论里证据最薄弱的一句话。

</details>

[更多提问示例](docs/guide.md#按工具选提示词) · [自动整理文献库](docs/guide.md#自动提取全库知识元) · [写作与核验](docs/guide.md#写作偏好与成稿核查)

<a id="docs"></a>

---

[连接与排障](docs/guide.md#更新与排障) · [更新记录](CHANGELOG.md) · [MIT 许可](LICENSE) · [第三方说明](THIRD_PARTY.md)

## 作者名片

<p align="center">
  <a href="assets/readme/author-card.webp"><img src="assets/readme/author-card.webp" width="800" alt="川柏同学的名片，含 GitHub Rimagination 和微信二维码"></a>
</p>

## Star History

<details open>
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
