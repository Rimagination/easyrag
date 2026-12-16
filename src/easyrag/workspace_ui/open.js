// A local citation is an immutable page named after its EasyRAG mark.
// The active viewer publishes a fresh binding at every login or restart.
(async () => {
  "use strict";
  const id = location.pathname.split("/").pop().match(/^([a-f0-9]{32})\.html$/);
  if (!id || location.protocol !== "file:") return;
  const status = document.querySelector("p");
  for (let attempt = 0; attempt < 15; attempt++) {
    const endpoint = document.createElement("script");
    window.easyRagReader = null;
    endpoint.src = "endpoint.js?v=" + Date.now();
    await new Promise(resolve => {
      endpoint.onload = endpoint.onerror = resolve;
      document.head.append(endpoint);
    });
    endpoint.remove();
    const {port, instance} = window.easyRagReader || {};
    if (Number.isInteger(port) && port > 0 && port <= 65535 && /^[a-f0-9]{32}$/.test(instance)) {
      const host = "http://127.0.0.1:" + port;
      try {
        const response = await fetch(host + "/api/reader", {signal: AbortSignal.timeout(1200),
          cache:"no-store", credentials:"omit", redirect:"error", referrerPolicy:"no-referrer"});
        const ready = response.ok && await response.json();
        if (ready.reader === 1 && ready.instance === instance) {
          location.replace(host + "/evidence/" + id[1]);
          return;
        }
      } catch (_) { /* The viewer may still be starting. Read the new binding on retry. */ }
    }
    await new Promise(resolve => setTimeout(resolve, 550));
  }
  status.textContent = "尚未连接到 EasyRAG。请先解锁资料盘，在 Codex 中说“用 EasyRAG 恢复本机引文阅读器”，然后刷新此页。";
})();
