const $ = (id) => document.getElementById(id);
const labels = { zotero: "Zotero", obsidian: "Obsidian", notion: "Notion" };
const displaySource = (source) => labels[source] || source;
let catalog = { projects: [], sources: [] };
let state = null;
let selected = null;
let rendered = null;
let version = 0;
let timer;
let editing = false;
let activeEvidence;
let previewRecord;
let previewRequest;
let previewUrl;
const evidenceControls = ".proof, .inline-citation";
const compact = window.matchMedia("(max-width: 720px)");
const docked = window.matchMedia("(min-width: 981px)");
let sidebarCollapsed = compact.matches && new URLSearchParams(location.search).has("project");

function element(tag, value, classes) {
  const result = document.createElement(tag);
  if (value !== undefined) result.textContent = value;
  if (classes) result.className = classes;
  return result;
}

async function api(path, data) {
  const response = await fetch(path, data === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data),
  });
  const value = await response.json();
  if (!response.ok) throw new Error(value.error || "请求未完成。");
  return value;
}

function notice(message = "") {
  $("notice").textContent = message;
  $("notice").hidden = !message;
}

function writeRoute() {
  const query = new URLSearchParams();
  if (state) query.set("project", state.id);
  if (selected) query.set("question", selected);
  history.replaceState(null, "", query.size ? "?" + query : "/");
}

function closeEvidence(restoreFocus = false) {
  const trigger = activeEvidence?.trigger;
  activeEvidence = null;
  $("viewer").hidden = true;
  $("desk").classList.remove("viewing");
  clearPreview();
  document.querySelectorAll(evidenceControls).forEach(button => button.setAttribute("aria-pressed", "false"));
  if (restoreFocus) trigger?.focus();
}

function showEvidence(run, item, index, trigger, collection = "questions") {
  const proof = item.proof;
  activeEvidence = { url: "/api/" + collection + "/" + run.id + "/evidence/" + index, trigger };
  $("viewer").hidden = false;
  document.querySelectorAll(evidenceControls).forEach(button =>
    button.setAttribute("aria-pressed", String(button.dataset.position === String(index))));
  $("desk").classList.add("viewing");
  $("paper-title").textContent = proof.title;
  const header = proof.column_labels?.[0]?.physical_page;
  const location = ["PDF 第 " + proof.physical_page + " 页"];
  if (proof.table) location.push(String(proof.table), "第 " + proof.row + " 行 · 第 " + proof.column + " 列");
  for (const path of [proof.row_labels, proof.column_labels]) {
    if (path?.length) location.push(path.map(label => label.text).join(" → "));
  }
  if (header && header !== proof.physical_page) location.push("表头在 PDF 第 " + header + " 页");
  $("locator").textContent = location.join(" / ");
  $("quote").textContent = proof.quote || "";
  $("quote").hidden = !proof.quote;
  $("original").onclick = () => api(activeEvidence.url + "/open", {}).catch(error => {
    viewerError(error.message);
  });
  $("cell-view").hidden = !proof.bbox;
  openImage(false);
  $("viewer").querySelector(".viewer-body").scrollTop = 0;
  if (!docked.matches && collection === "questions") $("close-viewer").focus();
}

function clearPreview() {
  previewRequest?.abort();
  const image = $("preview");
  image.onload = null;
  image.onerror = null;
  image.removeAttribute("src");
  image.hidden = true;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
}

function viewerError(message = "原 PDF 暂不可读。") {
  $("preview-error").textContent = message;
  $("preview-error").hidden = false;
}

async function openImage(crop) {
  if (!activeEvidence) return;
  clearPreview();
  $("preview-error").hidden = true;
  $("preview-location").hidden = true;
  $("page-view").setAttribute("aria-pressed", String(!crop));
  $("cell-view").setAttribute("aria-pressed", String(crop));
  const request = new AbortController();
  previewRequest = request;
  try {
    const response = await fetch(activeEvidence.url + "/page?view=" + (crop ? "crop" : "marked"),
      { signal: request.signal });
    if (!response.ok) {
      const error = await response.json().catch(() => null);
      if (!request.signal.aborted) viewerError(error?.error);
      return;
    }
    const top = response.headers.get("X-EasyRAG-Highlight-Top");
    const picture = await response.blob();
    if (request.signal.aborted) return;
    previewUrl = URL.createObjectURL(picture);
    const image = $("preview");
    image.classList.toggle("crop", crop);
    image.onerror = () => {
      image.hidden = true;
      viewerError();
    };
    image.onload = () => {
      if (crop || top === null) return;
      const panel = $("viewer").querySelector(".viewer-body");
      const visibleTop = panel.getBoundingClientRect().top;
      const mark = image.getBoundingClientRect().top + Number(top) * image.clientHeight - visibleTop;
      if (mark < 0 || mark > panel.clientHeight - 60) panel.scrollTop += mark - panel.clientHeight / 3;
    };
    $("preview-location").hidden = crop || top !== null;
    image.hidden = false;
    image.src = previewUrl;
  } catch {
    if (!request.signal.aborted) viewerError();
  }
}

function citationButton(run, item, index, inline = false) {
  const proof = item.proof;
  const page = "PDF 第 " + proof.physical_page + " 页";
  const button = element("button", inline ? String(index + 1) : page + " ↗", inline ? "inline-citation" : "proof");
  if (inline) {
    button.title = [item.group, item.field, proof.title, page].filter(Boolean).join(" · ");
    button.setAttribute("aria-label", "引用 " + (index + 1) + " · " + button.title);
  }
  button.type = "button";
  button.dataset.position = String(index);
  button.setAttribute("aria-controls", "viewer");
  button.setAttribute("aria-pressed", "false");
  button.onclick = () => showEvidence(run, item, index, button);
  return button;
}

function showArchived(projectId, questionId) {
  $("archive-open").hidden = true;
  $("archive-result").hidden = false;
  $("archive-result").href = "?project=" + projectId + "&question=" + questionId;
}

async function openCitation(id, number) {
  document.body.classList.add("citation-view");
  $("viewer").hidden = false;
  $("close-viewer").hidden = true;
  try {
    const index = Number(number) - 1;
    if (!/^[0-9a-f]{32}$/.test(id) || !Number.isInteger(index) || index < 0) throw new Error("找不到此引用。");
    previewRecord = await api("/api/previews/" + id);
    const item = previewRecord.outcome.findings[index];
    if (item?.status !== "已定位" || !item.proof?.physical_page) throw new Error("这条引用尚未核实。");
    document.title = "EasyRAG · PDF 第 " + item.proof.physical_page + " 页";
    showEvidence(previewRecord, item, index, null, "previews");
    if (previewRecord.project_id) showArchived(previewRecord.project_id, id);
    else $("archive-open").hidden = false;
  } catch (error) {
    document.body.classList.add("citation-unavailable");
    $("paper-title").textContent = error.message;
  }
}

function archiveError(message = "") {
  $("archive-error").textContent = message;
  $("archive-error").hidden = !message;
}

function syncArchiveName() {
  const isNew = !$("archive-project").value;
  $("archive-name-wrap").hidden = !isNew;
  $("archive-name").required = isNew;
}

$("archive-open").onclick = async () => {
  const button = $("archive-open");
  button.disabled = true;
  try {
    archiveError();
    $("archive-dialog").showModal();
    $("archive-save").disabled = true;
    const projects = await api("/api/projects");
    const options = projects.projects.map(project => {
      const option = element("option", project.name);
      option.value = project.id;
      return option;
    });
    const create = element("option", "新建课题");
    create.value = "";
    $("archive-project").replaceChildren(...options, create);
    $("archive-name").value = "";
    syncArchiveName();
    $("archive-save").disabled = false;
  } catch (error) {
    archiveError(error.message);
  } finally {
    button.disabled = false;
  }
};
$("archive-project").onchange = syncArchiveName;
$("archive-cancel").onclick = () => $("archive-dialog").close();
$("archive-form").onsubmit = async event => {
  event.preventDefault();
  const submit = $("archive-save");
  if (submit.disabled) return;
  submit.disabled = true;
  archiveError();
  try {
    const project = $("archive-project").value;
    const saved = await api("/api/previews/" + previewRecord.id + "/save",
      project ? { project_id: project } : { name: $("archive-name").value });
    $("archive-dialog").close();
    showArchived(saved.project_id, saved.question_id);
    $("archive-result").focus();
  } catch (error) {
    archiveError(error.message);
  } finally {
    submit.disabled = false;
  }
};

function renderAnswer(reading, run) {
  const { summary, answer_parts: parts, findings } = run.outcome;
  const citable = item => item?.status === "已定位" && item.proof?.physical_page && item.proof?.file_sha256;
  const shown = new Set();
  if (summary || parts?.length) {
    const prose = element("p", undefined, "summary");
    for (const part of parts || [summary]) {
      if (typeof part === "string") prose.append(document.createTextNode(part));
      else if (citable(findings[part])) {
        prose.append(citationButton(run, findings[part], part, true));
        shown.add(part);
      }
    }
    reading.append(prose);
  }
  const remaining = new Map();
  findings.forEach((item, index) => {
    if (!citable(item) || shown.has(index)) return;
    const group = item.group || "";
    if (!remaining.has(group)) remaining.set(group, []);
    remaining.get(group).push([item, index]);
  });
  for (const [group, items] of remaining) {
    const line = element("p", group ? group + "：" : "", "answer-values");
    items.forEach(([item, index], offset) => {
      if (offset) line.append(document.createTextNode("，"));
      line.append(document.createTextNode(item.field + " " + item.value + (item.unit ? " " + item.unit : "")),
        citationButton(run, item, index, true));
    });
    reading.append(line);
  }
}

function renderReading(run) {
  const reading = $("reading");
  const renderId = run ? run.id + run.state : "";
  if (renderId === rendered) return;
  rendered = renderId;
  $("project-scroll").scrollTop = 0;
  reading.replaceChildren();
  $("notes").hidden = true;
  $("note-status").textContent = "";
  if (!run) return;
  const heading = element("div", undefined, "question-line");
  heading.append(element("h2", run.question));
  reading.append(heading);
  if (run.state !== "done") {
    reading.append(element("p", run.state === "running" ? "检索中…" : (run.outcome?.error || "检索未完成。"),
      run.state === "running" ? "run-status" : "run-alert"));
    return;
  }
  const outcome = run.outcome;
  renderAnswer(reading, run);
  const labels = {
    no_lookup: "未检索", lookup_failed: "检索失败", read_failed: "读取失败", no_hit: "未命中",
    unavailable: "原件不可读", partial: "仅核实部分字段", unverified: "未核实字段",
    complete: "本轮字段已定位", timeout: "超时", failed: "执行失败", invalid_response: "返回内容无效"
  };
  if (outcome.attempts?.length) {
    const history = outcome.attempts.map((attempt, i) => {
      const text = labels[attempt.status] || "待核";
      const unreadable = attempt.lookup === "unavailable" && attempt.status !== "unavailable";
      return (i ? "补查" : "首轮") + text + (unreadable ? "，部分原件不可读" : "");
    });
    reading.append(element("p", history.join("。"), "evidence-source"));
  }
  $("notes").hidden = false;
  $("notes").open = Boolean(run.note);
  $("note").value = run.note || "";
  if (!outcome.findings.length) {
    reading.append(element("p", "无可引用证据", "no-evidence"));
    return;
  }
  const title = element("header", undefined, "evidence-title");
  const pending = outcome.findings.filter((item) => item.status !== "已定位").length;
  title.append(element("h3", "证据"));
  if (pending) title.append(element("small", pending + " 项待核"));
  reading.append(title);
  const papers = new Set(outcome.findings.map(item => item.proof?.title).filter(Boolean));
  if (papers.size === 1) reading.append(element("p", [...papers][0], "evidence-source"));
  const wrap = element("div", undefined, "table-wrap");
  const table = element("table");
  table.setAttribute("aria-label", "证据表");
  const header = table.createTHead().insertRow();
  for (const label of ["字段 / 分组", "原文值", "证据"]) {
    const col = element("th", label);
    col.scope = "col";
    header.append(col);
  }
  const body = table.createTBody();
  outcome.findings.forEach((item, index) => {
    const row = body.insertRow();
    const field = row.insertCell();
    field.append(element("b", item.field));
    if (item.group) field.append(element("small", item.group));
    const value = row.insertCell();
    value.append(element(item.value ? "strong" : "span", item.value || "待核", item.value ? "" : "pending"));
    if (item.value && item.unit) value.append(document.createTextNode(" " + item.unit));
    if (item.note) value.append(element("small", item.note));
    const evidence = row.insertCell();
    if (item.proof?.physical_page) {
      evidence.append(citationButton(run, item, index));
      if (papers.size > 1) evidence.append(element("small", item.proof.title));
    }
  });
  wrap.append(table);
  reading.append(wrap);
}

function render() {
  $("desk").classList.toggle("collapsed", sidebarCollapsed);
  $("toggle-sidebar").setAttribute("aria-expanded", String(!sidebarCollapsed));
  $("projects").replaceChildren(...catalog.projects.map((project) => {
    const button = element("button", project.name);
    if (state?.id === project.id) button.setAttribute("aria-current", "page");
    button.title = project.name;
    button.onclick = () => openProject(project.id).catch((err) => notice(err.message));
    return button;
  }));
  $("empty").hidden = Boolean(state);
  $("project").hidden = !state;
  $("scope-button").hidden = !state;
  $("history-section").hidden = !state?.questions.length;
  if (!state) return;
  $("project-title").textContent = state.name;
  const scope = state.scope.length ? state.scope.map(displaySource).join(" · ") : "全库";
  $("scope-button").textContent = scope + " ▾";
  $("scope-button").title = "资料范围 · " + scope;
  $("export").hidden = !state.questions.some((run) => run.state === "done");
  $("markdown").href = "/api/projects/" + state.id + "/export.md";
  $("sheet").href = "/api/projects/" + state.id + "/export.xlsx";
  $("history").replaceChildren(...state.questions.map((run) => {
    const button = element("button", run.question);
    if (run.id === selected) button.setAttribute("aria-current", "page");
    button.title = run.question;
    button.onclick = () => {
      selected = run.id;
      if (compact.matches) sidebarCollapsed = true;
      closeEvidence();
      writeRoute();
      render();
    };
    return button;
  }));
  renderReading(state.questions.find((run) => run.id === selected));
}

async function openProject(id, runId, polling = false) {
  const turn = ++version;
  clearTimeout(timer);
  const next = await api("/api/projects/" + id);
  if (turn !== version) return;
  if (!polling && (state?.id !== id || (runId && selected !== runId))) closeEvidence();
  if (!polling && compact.matches) sidebarCollapsed = true;
  state = next;
  selected = next.questions.some((run) => run.id === runId) ? runId : next.questions[0]?.id;
  writeRoute();
  render();
  if (next.questions.some((run) => run.state === "running")) {
    timer = setTimeout(() => openProject(id, selected, true).catch((err) => notice(err.message)), 2200);
  }
}

function openSettings(forProject = false) {
  editing = forProject;
  const form = $("project-form");
  form.reset();
  $("dialog-title").textContent = forProject ? "资料范围" : "新建课题";
  $("save-project").textContent = forProject ? "保存" : "创建";
  $("name-wrap").hidden = forProject;
  $("name").required = !forProject;
  $("source-options").replaceChildren(...catalog.sources.map((source) => {
    const label = element("label");
    const input = element("input");
    input.type = "checkbox";
    input.value = source;
    input.name = "source";
    input.checked = forProject && state.scope.includes(source);
    label.append(input, document.createTextNode(" " + displaySource(source)));
    return label;
  }));
  syncScope();
  $("settings-dialog").showModal();
}

function syncScope() {
  $("all-sources").setAttribute("aria-pressed", String(!$("source-options").querySelector(":checked")));
}

$("source-options").addEventListener("change", syncScope);
$("all-sources").onclick = () => {
  $("source-options").querySelectorAll(":checked").forEach(input => { input.checked = false; });
  syncScope();
};
$("new-project").onclick = () => openSettings();
$("toggle-sidebar").onclick = () => {
  sidebarCollapsed = !sidebarCollapsed;
  render();
};
compact.addEventListener("change", (event) => {
  sidebarCollapsed = event.matches && Boolean(state);
  render();
});
$("empty-create").onclick = () => openSettings();
$("scope-button").onclick = () => openSettings(true);
$("cancel-dialog").onclick = () => $("settings-dialog").close();
$("close-viewer").onclick = () => closeEvidence(true);
$("page-view").onclick = () => openImage(false);
$("cell-view").onclick = () => openImage(true);
const send = $("question-form").querySelector("button[type=submit]");
function syncComposer() {
  send.disabled = send.dataset.sending === "true" || !$("question").value.trim();
}
syncComposer();
$("question").addEventListener("input", syncComposer);
$("question").addEventListener("keydown", event => {
  if (!event.isComposing && (event.metaKey || event.ctrlKey) && event.key === "Enter" && !send.disabled) {
    event.preventDefault();
    $("question-form").requestSubmit();
  }
});
document.addEventListener("keydown", event => {
  if (event.key !== "Escape" || $("settings-dialog").open || $("archive-dialog").open || previewRecord) return;
  if ($("export").open) {
    $("export").open = false;
    $("export").querySelector("summary").focus();
  } else if (activeEvidence) closeEvidence(true);
});
document.addEventListener("click", event => {
  const menu = $("export");
  if (!menu.contains(event.target) || event.target.closest(".export-menu a")) menu.open = false;
});
$("project-form").onsubmit = async (event) => {
  event.preventDefault();
  const data = new FormData(event.target);
  try {
    const result = await api(editing ? "/api/projects/" + state.id + "/settings" : "/api/projects",
      { name: data.get("name"), sources: data.getAll("source") });
    $("settings-dialog").close();
    catalog = await api("/api/projects");
    await openProject(editing ? state.id : result.id, editing ? selected : null);
    notice();
  } catch (err) {
    $("settings-dialog").close();
    notice(err.message);
  }
};
$("question-form").onsubmit = async (event) => {
  event.preventDefault();
  const question = $("question").value;
  if (!question.trim() || send.dataset.sending === "true") return;
  const id = state.id;
  send.dataset.sending = "true";
  syncComposer();
  try {
    const run = await api("/api/projects/" + id + "/questions", { question });
    $("question").value = "";
    catalog = await api("/api/projects");
    await openProject(id, run.id);
    notice();
  } catch (err) {
    notice(err.message);
  } finally {
    delete send.dataset.sending;
    syncComposer();
  }
};
$("note-form").onsubmit = async (event) => {
  event.preventDefault();
  const id = selected;
  const value = $("note").value;
  try {
    await api("/api/questions/" + id + "/note", { note: value });
    const run = state?.questions.find(question => question.id === id);
    if (run) run.note = value;
    if (selected === id) $("note-status").textContent = "已保存";
  } catch (err) {
    notice(err.message);
  }
};

async function startup() {
  const query = new URLSearchParams(location.search);
  if (query.has("preview")) return openCitation(query.get("preview"), query.get("ref"));
  catalog = await api("/api/projects");
  const project = catalog.projects.find((entry) => entry.id === query.get("project")) || catalog.projects[0];
  if (project) await openProject(project.id, query.get("question"));
  else render();
}

startup().catch((err) => notice(err.message));
