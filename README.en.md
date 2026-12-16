<div align="center">

<img src="assets/readme/easyrag.svg" alt="A kingfisher carrying a gold bookmark" width="76" height="76">

# EasyRAG

**Ask a question about your library. Click a citation to check the original page.**

<p>
  <a href="#local-qa"><img src="assets/readme/search.svg" alt="Search · Local-first" width="106"></a>
  <a href="docs/guide.en.md#install-easyrag"><img src="assets/readme/platform.svg" alt="Codex · Windows x64" width="125"></a>
  <a href="LICENSE"><img src="assets/readme/license.svg" alt="License · MIT" width="82"></a>
</p>

[Overview](#plugin-overview) · [Features](#key-features) · [Quick start](#quick-start) · [Advanced use](#advanced-use)<br>
[User guide](docs/guide.en.md) · [简体中文](README.md)

</div>

<a id="plugin-overview"></a>

## <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/section-01-overview-en-dark.webp"><img src="assets/readme/section-01-overview-en.webp" width="100%" alt="01 Overview"></picture>

EasyRAG is an open-source plugin that lets AI agents search your local research library. When you’re writing a paper, review or report, ask a question in your own words. Your agent looks for evidence in the sources you select and links its answer to the original pages.

**Use a cloud agent or run the entire question and answer workflow locally.** Before working with sensitive material, [see how each option handles your data](#local-qa).

### 1. Libraries and clients

- **What can I search?** Local folders, Zotero, EndNote, Mendeley, Citavi, Obsidian and Logseq, including PDF, DOCX, XLSX, PPTX and Markdown files.
- **Which agents can I use?** We tested installation with Codex on Windows x64. Other agents that can launch a local MCP server can connect through their own settings. Tool access and citation display vary by client.

### 2. Questions to ask your AI agent

- **Reading papers.** Use EasyRAG to check my papers. Does spaced practice work equally well for learning vocabulary and solving math problems?
- **Preparing a report.** Use EasyRAG to check whether the two annual surveys are directly comparable.
- **Writing a review.** Use EasyRAG to find studies in my library that contradict this paragraph.

Send any of these prompts to your agent. Verified findings and figures get citations by default. In the example below, citation 4 opens the highlighted row in Table 2 of the original paper.

[![Five papers on spaced practice, with the original row in Table 2 highlighted on the right. Click to enlarge.](assets/readme/citation.png)](assets/readme/citation.png)

<p align="center"><sub><a href="docs/benchmarks.md#五篇论文的证据对照">5 papers · 10 passages · Check the sources</a>　Table 2 excerpt from <a href="https://doi.org/10.3389/fpsyg.2020.00811">Ebersbach &amp; Barzagar Nazari (2020)</a>, CC BY. Highlight added by EasyRAG.</sub></p>

<a id="key-features"></a>

## <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/section-02-features-en-dark.webp"><img src="assets/readme/section-02-features-en.webp" width="100%" alt="02 Key features"></picture>

### 1. From finding sources to writing a review

| Task | How EasyRAG helps |
| --- | --- |
| Find a source you remember | Search papers, reports and notes by keyword and meaning, even if all you remember is a concept, an experimental condition or a finding. |
| Check a number | Follow a citation to the PDF page to check groups, units and footnotes. Compare headings across page breaks and [process complex tables in the background](docs/benchmarks.md#table-timing). |
| Explain different findings | Compare study populations, methods, control groups and follow-up times to see which results are comparable. |
| Review interviews and notes | Group observations by theme and keep quotes linked to their context so you can check for exceptions. |
| Draft and revise a review | Build evidence tables, flag claims that go beyond the sources and export to Word, Markdown or HTML. |

<a id="local-qa"></a>

### 2. Local and cloud workflows

**When material must stay on your computer**, a local agent can use EasyRAG to find evidence and a local model to answer. This can keep unpublished work, interview transcripts and internal reports on the same machine. Set up the agent and answering model separately and check cloud fallback, logging and sync settings. [Local setup and privacy checks](docs/guide.en.md#use-a-local-agent)

**With a cloud agent**, EasyRAG selects relevant passages and pages locally before the model analyzes them. Indexes and highlights stay local. Questions, excerpts, file paths or page images may reach the model provider. External searches and model downloads require your approval.

<a id="results"></a>

### 3. Retrieval and model usage

We evaluated numerical lookups in abstracts, methods, body text and tables using one library of **308 PDFs**. The historical results below span several development builds and include papers in Chinese and English.

| Measure | Results |
| --- | --- |
| [Source pages and values](docs/benchmarks.md#page-coverage) | Across five batches, **58/80** questions landed on the right page first. After checking adjacent pages or searching further, **79/80** had the correct paper, page and both values. |
| [Cloud agent response time](docs/benchmarks.md#agent-comparison) | EasyRAG was faster on **15 of 16** paired questions. Mean time fell **60.0%**, from **40.21 to 16.09 seconds**. Both runs answered all 16 correctly. |
| [Cloud model tokens](docs/benchmarks.md#agent-comparison) | **14 of those 16** used fewer tokens. Total OpenAI tokens fell by **46.2%**. Counting only uncached input and output, usage fell by **25.5%**. |
| [Local model context](docs/benchmarks.md#local-agent) | On 32 questions, Qwen3.5 4B used **72.4% fewer input tokens** for answering after retrieval than when reading a known paper in chunks. Both methods passed all checks on **23/32** questions. |

Cloud timing includes page prefetching. Token savings do not directly measure subscription costs.

<details>
<summary>Test scope, question overlap and scoring</summary>

The cloud comparison reused an existing index. The 16 paired questions and the 32 local questions are subsets of the 80 above. Local and cloud usage are counted separately. These results cover numerical lookups. Review quality requires separate evaluation.

[Results by task and test conditions (Chinese)](docs/benchmarks.md) · [Compare on your own material (Chinese)](docs/benchmarks.md#如何用自己的资料做评测)

</details>

<a id="quick-start"></a>

## <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/section-03-quick-start-en-dark.webp"><img src="assets/readme/section-03-quick-start-en.webp" width="100%" alt="03 Quick start"></picture>

### 1. Choose where answers are generated

If your files must stay on your computer, [set up a local agent and model](docs/guide.en.md#use-a-local-agent) and test with the sample library first. Before using a cloud agent, check that you can share excerpts with its provider.

### 2. Install EasyRAG

Open the project in Codex or download the Windows x64 installer and its `.sha256` file from the [latest release](https://github.com/Rimagination/easyrag/releases/latest). Then send this prompt.

> Install EasyRAG, reuse local components and ask before going online. Check that the plugin works when you finish.

<details>
<summary>Hardware, downloads and other agents</summary>

Compatible NVIDIA GPUs support embeddings, reranking and table recognition. Other computers retain keyword search and optional CPU semantic search. Installing EasyRAG does not switch a cloud chat to local processing.

[Installation and other agents](docs/guide.en.md#install-easyrag) · [Download sizes and requirements](docs/guide.en.md#downloads-and-hardware)

</details>

### 3. Ask a question and select sources

Start a new chat and send the prompt below. Confirm the [folder or library](docs/guide.en.md#connect-a-library) to search. Your agent continues with your question and reuses the index for later searches.

> Use EasyRAG to check my library. Do larger city parks always support more bird species?

### 4. Check the answer

Open a citation. Which parks did the researchers compare? Did they count species or individual birds? If you don’t have papers on hand, [try the sample library](docs/guide.en.md#try-the-sample-library).

<a id="advanced-use"></a>

## <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/section-04-advanced-en-dark.webp"><img src="assets/readme/section-04-advanced-en.webp" width="100%" alt="04 Advanced use"></picture>

### 1. Follow up in the same chat

Continue the city park conversation to narrow the evidence and draft a review.

1. **Find exceptions.** Use EasyRAG to find smaller parks that had more bird species.
2. **Screen studies.** Use EasyRAG to keep only field surveys conducted during the breeding season.
3. **Extract data.** Use EasyRAG to put park area, survey counts and bird species counts in a table.
4. **Explain differences.** Use EasyRAG to check whether accounting for vegetation structure and park connectivity changed the findings.
5. **Write up the findings.** Use EasyRAG to turn these findings into a discussion paragraph and export it to Word.

### 2. Start a different task

| Task | What to ask |
| --- | --- |
| Find a paper | Use EasyRAG to find the paper that identified city birds from audio recordings. |
| Interpret a number | Use EasyRAG to check whether this survey’s response rate was based on forms sent or delivered. |
| [Compare editions](docs/benchmarks.md#两版生物多样性报告的对照) | Use EasyRAG to compare the two Living Planet Reports. Why do both show a 73% decline despite different end dates? |
| Read a table across pages | Use EasyRAG to combine the control group data from Table 5 and its continuation. |

<details>
<summary>More examples for study design, wording, interviews and peer review</summary>

| Task | What to ask |
| --- | --- |
| Compare experiments | Use EasyRAG to compare the delays before recall testing in these studies. |
| Check a claim | Use EasyRAG to check whether this study supports changing “associated with” to “caused”. |
| Review interviews | Use EasyRAG to find interviewees who thought renewal was too expensive. What did they say? |
| Review a draft | Use EasyRAG to check my references. Which claim in this discussion has the weakest support? |

</details>

[Prompts by tool](docs/guide.en.md#prompts-by-tool) · [Writing and review](docs/guide.en.md#write-and-revise)

---

[Troubleshooting](docs/guide.en.md#maintenance) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE) · [Third-party notices](THIRD_PARTY.md)

## About the author

<p align="center">
  <a href="assets/readme/author-card.webp"><img src="assets/readme/author-card.webp" width="800" alt="Contact card for 川柏同学 with GitHub handle Rimagination and WeChat QR code"></a>
</p>

## Star History

<details>
<summary>View GitHub stars over time for EasyRAG</summary>

<p align="center">
  <a href="https://www.star-history.com/?repos=Rimagination%2Feasyrag&amp;type=date&amp;legend=top-left">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=Rimagination%2Feasyrag&amp;type=date&amp;legend=top-left&amp;theme=dark">
      <img src="https://api.star-history.com/svg?repos=Rimagination%2Feasyrag&amp;type=date&amp;legend=top-left" alt="EasyRAG · GitHub Star History" width="720">
    </picture>
  </a>
</p>

</details>

[Open the interactive Star History chart](https://www.star-history.com/?repos=Rimagination%2Feasyrag&type=date&legend=top-left)
