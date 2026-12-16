(() => {
  "use strict";
  const alone = document.body.classList.contains("er-alone");
  const $ = name => document.getElementById("er-" + name);
  document.body.insertAdjacentHTML("beforeend", `<aside id="er-source" hidden aria-label="引文证据">
<header>
<nav><span id="er-ref"></span><a id="er-orig" target="_blank" rel="noopener">打开原件 ↗</a><button id="er-close" aria-label="关闭预览">关闭</button></nav>
<strong id="er-paper"></strong>
<nav><select id="er-pick" aria-label="切换证据"></select><span id="er-hint"></span></nav>
<div id="er-warning" role="status"></div></header>
<div id="er-view"><div id="er-message" role="status"></div><div id="er-sheet" hidden></div></div>
<footer><button id="er-toggle" aria-pressed="true">高亮</button><button id="er-minus" aria-label="缩小">−</button><span id="er-scale">100%</span><button id="er-plus" aria-label="放大">＋</button><button id="er-jump">定位原句</button></footer>
</aside>`);
  const sheet = $("sheet"), view = $("view");
  let active, entries, token, current, request, imageUrl;
  let zoom = 1;

  async function reader(signal) {
    if (alone) return location.origin;
    const config = document.querySelector('meta[name="easyrag-reader"]')?.content;
    if (location.protocol !== "file:" || !config?.startsWith("file:")) {
      throw new Error("请在本机打开核对版文件。");
    }
    const endpoint = document.createElement("script");
    window.easyRagReader = null;
    endpoint.src = config + "?v=" + Date.now();
    await new Promise(resolve => {
      endpoint.onload = endpoint.onerror = resolve;
      document.head.append(endpoint);
    });
    endpoint.remove();
    const {port, instance} = window.easyRagReader || {};
    if (Number.isInteger(port) && port > 0 && port <= 65535 && /^[0-9a-f]{32}$/.test(instance)) {
      const host = "http://127.0.0.1:" + port;
      try {
        const options = {signal: AbortSignal.timeout(1600), credentials:"omit", referrerPolicy:"no-referrer",
                         redirect:"error", cache:"no-store"};
        const response = await fetch(host + "/api/reader", options);
        const ready = response.ok && await response.json();
        if (ready.reader === 1 && ready.instance === instance) return host;
      } catch (_) {
        if (signal.aborted) return;
      }
    }
    throw new Error("请在 Codex 中说“用 EasyRAG 恢复本机引文阅读器”，然后重试。");
  }

  function reset() {
    request?.abort();
    current = null;
    sheet.hidden = true;
    sheet.replaceChildren();
    if (imageUrl) URL.revokeObjectURL(imageUrl);
    imageUrl = null;
  }

  function focusEvidence() {
    if (!current || sheet.hidden) return;
    const rect = current.key[0] || current.context[0];
    if (!rect) return;
    view.scrollTo({
      top: Math.max(0, rect[1] * sheet.clientHeight - view.clientHeight * .33),
      left: Math.max(0, (rect[0] + rect[2]/2) * sheet.clientWidth - view.clientWidth/2)
    });
  }

  async function show() {
    reset();
    request = new AbortController();
    const {signal} = request;
    const i = Number($("pick").value);
    const item = entries[i];
    const path = "/evidence/" + token + "/" + i;
    $("hint").textContent = item.cell_hint || item.field || "";
    $("orig").removeAttribute("href");
    $("message").hidden = false;
    $("message").textContent = "正在核对原件…";
    $("warning").textContent = "";
    $("jump").textContent = item.cell_hint ? "定位单元格" : "定位原句";
    try {
      const origin = await reader(signal);
      if (signal.aborted) return;
      const response = await fetch(origin + path + "/page", {
        signal, credentials: "omit", referrerPolicy: "no-referrer", cache: "no-store", redirect:"error"
      });
      if (!response.ok) {
        const msg = response.status === 409 ? "原件已变化，无法确认原页。请重新核对文献。"
                                            : "暂时找不到原件或标记，请检查资料盘是否已连接。";
        throw new Error(msg);
      }
      const marks = JSON.parse(response.headers.get("X-Evidence"));
      const data = await response.blob();
      if (signal.aborted) return;
      $("orig").href = origin + path + "/pdf#page=" + item.page;
      const img = new Image();
      img.alt = "原文第 " + item.page + " 页";
      imageUrl = URL.createObjectURL(data);
      img.src = imageUrl;
      await img.decode();
      if (signal.aborted) return;
      sheet.append(img);
      for (const kind of ["context","key"]) for (const [x,y,w,h] of marks[kind]) {
        const el = document.createElement("i");
        if (kind === "key") el.classList.add("focus");
        Object.assign(el.style,{left:x*100+"%", top:y*100+"%", width:w*100+"%", height:h*100+"%"});
        sheet.append(el);
      }
      current = marks;
      $("message").hidden = true;
      sheet.hidden = false;
      if (!marks.key.length) $("warning").textContent = "已核对原页，无法唯一定位证据，未高亮。";
      view.scrollTo(0, 0);
      requestAnimationFrame(focusEvidence);
    } catch (err) {
      if (signal.aborted) return;
      $("message").textContent = err instanceof TypeError ? "本机查看器连接中断，请重试。" : err.message;
      $("jump").textContent = "重试";
    }
  }

  function open(items, selected, title, label) {
    entries = items;
    $("source").hidden = false;
    if (!alone) document.body.classList.add("er-reading");
    $("ref").textContent = label;
    $("paper").textContent = title;
    $("pick").replaceChildren(...items.map((e,i) => new Option(
      "第 " + e.page + " 页" + (items.length > 1 ? "  ·  " + (i+1) + " / " + items.length : ""), i)));
    $("pick").selectedIndex = Math.max(0,selected);
    $("pick").disabled = items.length === 1;
    zoom = 1;
    scale(0);
    show();
  }

  function scale(change) {
    zoom = Math.max(1,Math.min(3,zoom+change));
    $("scale").textContent = Math.round(zoom*100)+"%";
    sheet.style.width = alone ? "min(" + 100*zoom + "%," + Math.round(960*zoom) + "px)" : $("scale").textContent;
    focusEvidence();
  }

  $("pick").onchange = show;
  $("jump").onclick = () => current ? focusEvidence() : show();
  $("toggle").onclick = () => $("toggle").setAttribute("aria-pressed", String(!sheet.classList.toggle("clean")));
  $("minus").onclick = () => scale(-.25);
  $("plus").onclick = () => scale(.25);
  $("close").onclick = () => {
    reset();
    $("source").hidden = true;
    document.body.classList.remove("er-reading");
    if (active) {
      active.classList.remove("active");
      active.focus({preventScroll:true});
      active.scrollIntoView({block:"center"});
    }
  };
  document.addEventListener("keydown", e => {
    if (e.key === "Escape" && !alone && !$("source").hidden) $("close").click();
  });
  window.addEventListener("resize", focusEvidence);

  if (alone) {
    token = location.pathname.split("/").pop();
    fetch("/api/marks/" + token).then(r => r.json()).then(items => {
      if (!items.length) throw new Error();
      open(items, 0, items[0].title, "原文证据");
    }).catch(() => {
      $("source").hidden = false;
      $("message").textContent = "找不到本机的证据标记。";
    });
  } else {
    document.querySelectorAll("sup a[data-evidence]").forEach(a => {
      a.addEventListener("click", e => {
        if (e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return;
        const group = a.closest("sup");
        const marker = a.closest(".cite-pages")?.querySelector("a") || a;
        const binding = JSON.parse(marker.dataset.evidence);
        if (!group || !binding.items?.length) return;
        e.preventDefault();
        active?.classList.remove("active");
        active = marker;
        active.classList.add("active");
        token = binding.id;
        open(binding.items, binding.items.findIndex(item => item.uri === a.href),
             binding.title,"文献 " + binding.number);
        if (a !== active) a.blur();
        active.scrollIntoView({block:matchMedia("(max-width:960px)").matches ? "start" : "center"});
      });
    });
  }
})();
