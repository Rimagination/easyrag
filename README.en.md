<div align="center">

<img src="assets/readme/easyrag.svg" alt="A kingfisher carrying a gold bookmark" width="76" height="76">

# EasyRAG

[简体中文](./README.md) · **English**

**Search Zotero, EndNote, Obsidian and local folders with an AI agent. Open a citation to check the original PDF page.**

<p>
  <a href="#local-qa"><img src="assets/readme/search.svg" alt="Search · Local-first" width="106"></a>
  <a href="docs/guide.en.md#install-easyrag"><img src="assets/readme/platform.svg" alt="Codex · Windows x64" width="125"></a>
  <a href="LICENSE"><img src="assets/readme/license.svg" alt="License · MIT" width="82"></a>
</p>

[Quick start](#quick-start) · [Overview](#plugin-overview) · [Features](#key-features) · [Advanced use](#advanced-use)<br>
[User guide](docs/guide.en.md) · [How it works](#approach)

</div>

**First time here?** [Install EasyRAG](#quick-start), choose two papers you know and ask your assistant to compare them.

```text
Compare the sample sizes and inclusion criteria in these two papers. Give the PDF page for every number. Mark missing details as “not reported.”
```

Open one citation and match its value to the PDF. [Try the sample library](docs/guide.en.md#try-the-sample-library) if you are still setting up your sources.

<a id="plugin-overview"></a>

## <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/section-01-overview-en-dark.webp"><img src="assets/readme/section-01-overview-en.webp" width="100%" alt="01 Overview"></picture>

EasyRAG is an open-source **Agentic RAG** plugin for your local research library. Connect your papers, reports and notes once and use them across chats.

Your AI assistant (the agent) decides how to search, which sections to read and what to look up if evidence is missing. EasyRAG searches your library locally, checks the original text and returns citations that link directly to the source pages.

### 1. Libraries and clients

Connect folders, Zotero, EndNote, Obsidian and more. We tested installation with **Codex on Windows x64**. [Connect other clients via MCP](docs/guide.en.md#connect-through-local-mcp)

### 2. Ask your AI assistant

> Use EasyRAG to check my library. Does spaced practice work equally well for learning vocabulary and solving math problems?

Open citation 4 to see the relevant row highlighted in Table 2 of the original paper.

[![Five papers on spaced practice, with the original row in Table 2 highlighted on the right. Click to enlarge.](assets/readme/citation.png)](assets/readme/citation.png)

<p align="center"><sub><a href="docs/benchmarks.md#五篇论文的证据对照">5 papers · 10 passages · Check the sources</a>　Table 2 excerpt from <a href="https://doi.org/10.3389/fpsyg.2020.00811">Ebersbach &amp; Barzagar Nazari (2020)</a>, CC BY. Highlight added by EasyRAG.</sub></p>

<a id="section-reading"></a>

### 3. Let the agent choose what to read

> Use EasyRAG to check paper 4. Browse the outline and choose what to read. How far apart were the two practice sessions? How long after the last session did students take the test? Quote the passage and give the page number.

All four subsections of **Materials and Methods** start on page 3. To check the schedule, the agent chose **Design** from the outline. The first sentence gives both intervals.

<a href="assets/readme/section-read-en.png">
  <picture>
    <source media="(max-width: 640px)" srcset="assets/readme/section-read-en-mobile.png">
    <img src="assets/readme/section-read-en.png" width="100%" alt="The agent selects Design from the outline. Page 3 shows practice sessions with no gap, a one-day gap or an 11-day gap. The test followed one or five weeks later. Click to enlarge.">
  </picture>
</a>

<p align="center"><sub>Screenshot of selected results from a local EasyRAG 0.2.0 MCP session, formatted for display · <a href="https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2020.00811/pdf#page=3">Ebersbach &amp; Barzagar Nazari (2020), p. 3</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Page cropped and highlighted.</sub></p>

<a id="key-features"></a>

## <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/section-02-features-en-dark.webp"><img src="assets/readme/section-02-features-en.webp" width="100%" alt="02 Key features"></picture>

### 1. From finding sources to writing a review

- **Find a paper.** Search by keyword or meaning, even if you remember only a method or finding.
- **Read by section.** EasyRAG preserves the PDF bookmark hierarchy. When bookmarks are missing, it uses the printed contents, headings and section numbers to reconstruct the outline. The agent can [read a section with or without its subsections](docs/guide.en.md#let-the-agent-select-sections) and check the original pages for gaps or cut-off sentences.
- **Compare studies.** [Check measures across up to six PDFs](docs/guide.en.md#compare-a-measure-across-papers). Recheck missing values and keep both passages when sources disagree.
- **Write a review.** Organize evidence in a table, export to Word, Markdown or HTML, and [revisit saved findings](docs/guide.en.md#recheck-saved-research) in later chats.

<a id="local-qa"></a>

### 2. Local and cloud workflows

Search runs locally. A cloud assistant may send questions, excerpts, file paths or page images to its provider. For sensitive material, [set up a local agent and check privacy settings](docs/guide.en.md#use-a-local-agent).

<a id="results"></a>
<a id="approach"></a>

### 3. How EasyRAG works

**EasyRAG reuses local indexes, gives the model relevant passages, and links each key finding to its source.**

<a href="assets/readme/route-en.webp">
  <picture>
    <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="assets/readme/route-en-mobile-dark.webp">
    <source media="(max-width: 640px)" srcset="assets/readme/route-en-mobile.webp">
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/route-en-dark.webp">
    <img src="assets/readme/route-en.webp" width="100%" alt="Agentic RAG with EasyRAG. The agent chooses sections from an outline, looks up a DOI or page, runs a hybrid search or compares papers. EasyRAG searches locally and checks the original text, figures and tables. The agent follows up on missing evidence, cites source pages and can revisit saved findings when sources change. Open the full diagram.">
  </picture>
</a>

<a id="quick-start"></a>

## <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/section-03-quick-start-en-dark.webp"><img src="assets/readme/section-03-quick-start-en.webp" width="100%" alt="03 Quick start"></picture>

### 1. Install EasyRAG

Open the project in Codex or give it the [Windows installer and checksum](https://github.com/Rimagination/easyrag/releases/latest). Send this prompt.

> Install EasyRAG. Check the source and integrity, reuse local components, ask before going online and verify the installation.

[Installation guide](docs/guide.en.md#install-in-codex) · [Hardware and download sizes](docs/guide.en.md#downloads-and-hardware)

### 2. Choose sources and ask

Restart Codex, start a new chat and send the question below. Choose a [library](docs/guide.en.md#connect-a-library) when prompted or [try a sample question](docs/guide.en.md#try-the-sample-library) with the built-in library.

> Use EasyRAG to check my library. Do larger city parks always support more bird species?

### 3. Check the answer

Open a citation. Did the researchers count **species** or **individual birds**?

<a id="advanced-use"></a>

## <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/section-04-advanced-en-dark.webp"><img src="assets/readme/section-04-advanced-en.webp" width="100%" alt="04 Advanced use"></picture>

### Inputs and evidence

| Question | What to check |
| --- | --- |
| Which paper reports this number? | Follow the citation to the source page and check the unit and denominator. |
| Why do two papers disagree? | Compare sample selection, outcomes and study periods. Keep unsupported differences open. |

### 1. Follow up in the same chat

- Use EasyRAG to find smaller parks that had more bird species.
- Use EasyRAG to put park area, survey counts and bird species counts in a table.
- Use EasyRAG to turn the findings into a discussion paragraph and export it to Word.

### 2. Try another task

<details>
<summary>Compare papers, read tables across pages or check a draft</summary>

- Use EasyRAG to compare enrollment and follow-up counts across these three papers.
- Use EasyRAG to combine the control group data from Table 5 and its continuation.
- Use EasyRAG to check my references. Which claim in this discussion has the weakest support?

</details>

[More prompts](docs/guide.en.md#prompts-by-tool) · [Organize your library](docs/guide.en.md#recheck-saved-research) · [Writing and review](docs/guide.en.md#write-and-revise)

---

[Troubleshooting](docs/guide.en.md#maintenance) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE) · [Third-party notices](THIRD_PARTY.md)

## About the author

<p align="center">
  <a href="assets/readme/author-card.webp"><img src="assets/readme/author-card.webp" width="800" alt="Contact card for 川柏同学 with GitHub handle Rimagination and WeChat QR code"></a>
</p>

## Star History

<details open>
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
