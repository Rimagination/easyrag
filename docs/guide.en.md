# EasyRAG user guide

[Home](../README.en.md) · [Install](#install-easyrag) · [Sources](#choose-your-sources) · [Ask and verify](#ask-and-verify) · [Writing](#write-and-revise) · [Maintenance](#maintenance) · [简体中文](guide.md)

## Install EasyRAG

### Connect through local MCP

Your agent must support launching a local MCP server over stdio. If your data must stay local, [choose a local model first](#use-a-local-agent). Then open the EasyRAG project in your agent and ask the following.

> Check whether you can connect to EasyRAG using this project's MCP settings. If you can, connect and verify that the search tools are available without opening my papers.

### Use a local agent

**Start in your local client from the first message.** A cloud agent receives the question itself, even if the library search runs locally. Your question alone could reveal unpublished findings.

Choose an agent that can launch a local MCP server and pass tools to a local model that supports tool calling. We ran Qwen3.5 4B in Ollama with an experimental program that connected the model to EasyRAG. The installer includes neither the test program nor the answering model.

**Try the sample before connecting private material.**

1. Prepare the models and dependencies. Select a model endpoint on this computer. Disable cloud fallback, external search and automatic log uploads. Check whether chats, source folders or exports sync to cloud storage.
2. Connect EasyRAG as described above and select the sample library only. Once connected, limit the available tools to status, search and page reading.
3. If your test environment permits, disconnect from the internet. Start a fresh local chat and ask a new question. You can adapt this prompt to ask about just one group.

> Use EasyRAG to check the Linden sample study. How many percentage points separated the two groups’ recall rates on day seven?

Check the tool history for an EasyRAG search and PDF page 2. [Compare the answer with the sample](#try-the-sample-library). If the client requests a cloud model, stop before connecting private files.

An offline test checks whether the task needs internet access. A client may still sync history after reconnecting. Review logging, sync and outbound traffic policies before handling sensitive material. Check original files locally and keep screenshots and logs out of cloud chats. [Scope of the local test (Chinese)](benchmarks.md#local-agent)

### Install in Codex

We tested this installation on Windows x64. Other clients may handle tool setup, plugin selection and citation links differently.

Give Codex a trusted Windows package or open the project. Pick the prompt that matches your starting point.

> Install EasyRAG in Codex from the project I have open. Reuse local components, ask before going online and verify the installation.

> Install EasyRAG from the Windows package I provided. Check its source, integrity and system requirements. Reuse local components, ask before going online, then verify the installation.

Restart Codex after installation and try the sample prompt in a new chat. To install manually on Windows x64, open Install.cmd. Choose Y to allow required downloads or O to use only cached components. Installation does not read your papers.

### Downloads and hardware

The installer checks for an NVIDIA GPU with driver 580 or newer, compute capability 7.5 or higher and at least 3,900 MiB of VRAM. It tests Qwen3-Embedding-0.6B Q8, Qwen3-Reranker-0.6B Q8 and PaddleOCR-VL-1.8 locally. Allow about 3.21 GB for the models plus about 2 GB for GPU runtime downloads and additional dependencies. Verified files are reused. If the installer reports ER07, check the driver, free space and missing components before retrying.

Without a compatible GPU, you can still search by keyword or opt into CPU semantic search.

## Choose your sources

Try the sample material or connect your own library. If your library is already connected, go straight to your question.

### Try the sample library

You can try this with the simulated material before connecting any personal files.

> Use EasyRAG to check the Linden sample study. How many percentage points separated the groups on day seven? What about a month later?

Open **PDF page 2**. Recall was 37% for spaced practice and 25% for massed practice, a **12 percentage point** difference. The study reports no later assessment. If your library is already connected, keep it connected and ask your own question instead.

### Connect a library

Confirm the sources you want to search. Standard installations create vectors for the selected documents and reuse them on later searches. Indexes and highlights stay local. A cloud agent may receive excerpts, file paths or page images.

> Use EasyRAG to find local reference libraries and notebooks. Let me choose one, confirm the scope with me, then connect it and tell me how many documents I can search.

> Connect my Zotero library to EasyRAG. Show how many records and local full texts are available and wait for my confirmation.

> Connect the folder I selected to EasyRAG. Include PDFs only. Show the scope and file count before I confirm.

## Checking several measurements

Try “Use EasyRAG to compare changes in species richness and cover across these studies. Separate treatment and control groups.” Evidence can arrive in batches. Related sentences from the same verified page are shown separately. Check missing values, tables and conflicting results against the originals. To share read-only retrieval across agent sessions, see the [local service setup](development.md#在多个会话之间复用只读检索服务) in Chinese.

## Ask and verify

### Let the agent select sections

> Check the outline first. Read the study area and sampling design, then verify the appendix table cited there. How were the plots selected? Cite the original pages.

Use `easyrag_outline` to browse the full hierarchy, then `easyrag_read_section` for the selected nodes. Subsections are included by default. Set `include_children=false` to read the parent alone. Follow `next_offset` to continue. Refresh the outline if the document or indexed structure changes. Existing indexes work without re-embedding.

For numbered body sections read with children, `section_check.status` reports numbering consistency. A `recovered` range already includes the text across a mistaken split. Follow `next_offset` on that section. For `review`, inspect the flagged pages and nearby headings. A `matched` result only covers identified numbers. Check page coverage for missing text.

The outline preserves PDF bookmark relationships first. Indexed headings and consistent section numbering can fill gaps. For PDFs without bookmarks, EasyRAG aligns printed contents with body pages, adds numbered subsections, and screens running text, measurements and table rows. When alignment fails it falls back to body headings. Suspected sentence breaks trigger a bounded original-page check. Verify any supplemental text in `end_check` separately. Page-only bookmarks (`bookmark_page`) may overlap adjacent sections. Check the original when boundaries are uncertain or headings are missing. The outline summarizes indexed coverage. Use `easyrag_page_coverage` to compare physical pages against the PDF text layer and flag gaps, encoding issues and image pages. It never runs OCR.

Passages retain evidence IDs, character ranges and physical pages. A `unique_page_text` match locates the quote on the page. Check context, groups and units before citing it.

### Compare a measure across papers

For quantitative questions, EasyRAG picks numerical sentences from existing keyword and vector results, then reopens the matching PDF version. Multiple values, dependent wording or missing group labels can trigger a wider reading on the same page. This runs locally without rebuilding the library.

Agents should map values, parentheses, units and time points in source order before answering in the requested order. If two models fit, present both with their citations. A single follow-up can focus on missing labels within a confirmed document. Label matches are reading hints. A missing label does not establish absence.

> Use EasyRAG to find the sample size and follow-up period for each study. ① Wetland restoration and birds ② Pollinators at field margins ③ Plant diversity in urban parks. Give the paper, original value, unit and page for each result. Flag differences between the abstract and the main text.

Replace the examples with distinctive title fragments or identifiers. The study numbers follow your question. Check the paper, group and time period before citing a value. Keep a separate source for each paper even if two studies report the same number. The workspace shows follow-up attempts separately and rechecks the source before retaining earlier findings. Other agents control their own tool use. See the [evaluation](comparison-benchmark.md).

### Ask about a claim

Once your AI agent is connected to EasyRAG, start a new chat and try this prompt.

> Use EasyRAG to check whether “Larger city parks always support more bird species” is too strong a claim.

Replace the claim with your own. In the Codex desktop app, type `@` and choose the EasyRAG plugin or its EasyRag skill. In Codex CLI, use `$` or `/skills`. Verified claims and figures get citations by default, including in follow-ups. If your client cannot display links, use the source and page number to check the original.

### Search and verify

Click a citation to check group labels, units and dates. For complex tables, open the page while recognition runs in the background. Stay in the same chat until verification finishes. Treat unverified cells as pending. Closing the session stops unfinished jobs, while completed results can be reused.

> Use EasyRAG to find the means for both groups in Table 5 and its continuation.

> Use EasyRAG to check my papers. Does spaced practice work equally well for learning vocabulary and solving math problems?

> Use EasyRAG to repeat the same search with semantic search and the same filters. Reuse local models and ask before downloading anything.

> Use EasyRAG to compare the time periods and sample sizes in these biodiversity reports.

### Find a figure in a paper

> Use EasyRAG to find box plots comparing species richness across habitats.

> Use EasyRAG to check what panels B and D compare in this figure.

EasyRAG looks for caption text in the existing index and returns papers and page numbers. It checks the PDF version before showing a whole page or a sheet of up to three candidate pages. The agent can open a larger original to verify panels, units and legends. For batch requests, it can shortlist pages from text before requesting images.

Scans without indexed captions and queries based only on appearance can be missed. If you use a cloud agent, returned text and previews enter its context.

### Prompts by tool

**Zotero · Write a literature review**

> Use EasyRAG to review how green space size and connectivity affect bird diversity using my Zotero papers.

**EndNote · Check claims against evidence**

> Use EasyRAG to find experiments in my EndNote library where spaced practice improved long-term vocabulary recall.

**Citavi · Outline a review**

> Use EasyRAG to outline a review of how digital museum exhibits affect learning based on my Citavi papers.

**Mendeley Desktop · Compare methods**

> Use EasyRAG to compare how the studies in my Mendeley Desktop library measured remote work productivity.

**Mendeley Reference Manager · Extract results**

> Use EasyRAG to tabulate the ImageNet top-1 accuracies in my local Mendeley Reference Manager papers.

**Obsidian · Analyze interviews**

> Use EasyRAG to analyze my Obsidian interview notes. Why did customers decide against renewing?

**Logseq · Compare authors’ views**

> Use EasyRAG to compare views on educational equity in my Logseq reading notes.

**Notion · Summarize decisions**

> Use EasyRAG to list the decisions, owners and deadlines in my local Notion meeting notes.

**Local folder · Compare annual reports**

> Use EasyRAG to compare the annual reports in this folder. Which year had the highest R&D spending as a share of revenue?

## Write and revise

> Use EasyRAG to review spaced practice by learning task and compare findings and limitations across studies.

> Use EasyRAG to revise only the discussion. Check the citations, restore missing conditions and narrow unsupported claims.

> Use EasyRAG to export a Word copy for sharing. Check it for local paths and private information first.

## Recheck saved research

On exFAT, a quick edit can leave both the file size and timestamp unchanged. EasyRAG hashes the selected files locally during preview, confirmation, file checks and refresh. Large libraries can take longer to check. Preview does not parse attachments or build an index. Changes after preview require fresh confirmation. A normal refresh checks existing records and reuses unchanged evidence and vectors.

> Use EasyRAG to revisit our conclusion on species richness. Do new papers disagree?

Refresh keeps each source’s PDF parsing policy. A unique match after a move within a folder source keeps its original title, citations and vectors. Cross-source moves and ambiguous matches need review. The status tool reports metadata-only records, OCR gaps and pending embeddings. An optional file check compares file size and modification time. Citations verify the content hash.

Search results and locally extracted claims start as candidates. Verification confirms the cited excerpt or cell. Review the scientific interpretation separately. Keep opposing results visible and recheck stale items before exporting. Use the same study key for papers reporting a shared dataset. Bulk knowledge extraction and ongoing local updates are opt-in. Automatic updates keep previously processed evidence after rule changes. Explicit sync re-evaluates older candidates in the selected sources without rebuilding document embeddings. Check comparators, units and the direction of each outcome against the original sentence.

## Maintenance

> Check whether EasyRAG is available in this chat. If I need to restart Codex, tell me what to do next.

> Find out why EasyRAG cannot find the documents I just added. Check the connection and local files, ask before refreshing the index, then repeat my search.

> I want to switch EasyRAG libraries. List my connections and explain the impact before I confirm. Keep the original files.
