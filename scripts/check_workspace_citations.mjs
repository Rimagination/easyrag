import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [origin, version, caseFile, reportFile, fingerprint] = process.argv.slice(2);
const report = { version, fingerprint, origin, checkedAt: new Date().toISOString(), cases: [] };
const normalized = (text) => text.normalize("NFKC").replace(/\s+/g, "");
const pause = (ms) => new Promise(resolve => setTimeout(resolve, ms));

async function until(check, failure, timeout = 15_000) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    const value = await Promise.resolve().then(check).catch(() => null);
    if (value) return value;
    await pause(200);
  }
  throw new Error(failure);
}

async function get(path) {
  const response = await fetch(origin + path, { signal: AbortSignal.timeout(10_000) });
  assert.equal(response.status, 200, path);
  return response;
}

async function browserSession(path, profile) {
  const browser = spawn(path, ["--headless=new", "--disable-gpu", "--no-first-run",
    "--remote-debugging-port=0", "--user-data-dir=" + profile, "about:blank"],
  { windowsHide: true, stdio: "ignore" });
  let startupError;
  browser.on("error", error => { startupError = error.message; });
  let socket;
  try {
    const port = await until(async () => {
      const file = await readFile(join(profile, "DevToolsActivePort"), "utf8");
      return file.split(/\r?\n/)[0];
    }, "Chromium did not start");
    const targets = await (await fetch("http://127.0.0.1:" + port + "/json/list")).json();
    socket = new WebSocket(targets.find(target => target.type === "page").webSocketDebuggerUrl);
    await new Promise((resolve, reject) => {
      socket.addEventListener("open", resolve, { once: true });
      socket.addEventListener("error", reject, { once: true });
    });
    let sequence = 0;
    const pending = new Map();
    socket.addEventListener("message", ({ data }) => {
      const response = JSON.parse(data);
      if (!pending.has(response.id)) return;
      pending.get(response.id)(response);
      pending.delete(response.id);
    });
    const send = (method, params = {}) => new Promise((resolve, reject) => {
      const id = ++sequence;
      const timeout = setTimeout(() => {
        pending.delete(id);
        reject(new Error("Chromium timed out: " + method));
      }, 10_000);
      pending.set(id, response => {
        clearTimeout(timeout);
        if (response.error) reject(new Error(response.error.message));
        else resolve(response.result);
      });
      socket.send(JSON.stringify({ id, method, params }));
    });
    const evaluate = async expression => {
      const response = await send("Runtime.evaluate", { expression, returnByValue: true });
      return response.result.value;
    };
    await send("Emulation.setDeviceMetricsOverride", { width: 1200, height: 920, deviceScaleFactor: 1, mobile: false });
    return { send, evaluate, close: () => { socket.close(); browser.kill(); } };
  } catch (error) {
    socket?.close();
    browser.kill();
    throw new Error(startupError || error.message);
  }
}

async function checkCitation(browser, test) {
  const { project, question, reference, page, row, column, quote, sha256, value } = test;
  const position = reference - 1;
  const projectData = await (await get("/api/projects/" + project)).json();
  const saved = projectData.questions.find(item => item.id === question);
  assert.equal(saved?.state, "done");
  const item = saved.outcome.findings[position];
  assert.equal(item?.status, "已定位");
  assert.equal(item.proof.physical_page, page);
  if (row !== undefined) {
    assert.equal(item.proof.row, row);
    assert.equal(item.proof.column, column);
    assert.equal(item.value, value);
  }
  if (quote) assert.ok(normalized(item.value).includes(normalized(quote)));
  assert.equal(item.proof.file_sha256, sha256);
  const path = "/api/questions/" + question + "/evidence/" + position;
  const marked = await get(path + "/page?view=marked");
  const top = marked.headers.get("X-EasyRAG-Highlight-Top");
  assert.ok(top !== null && Number(top) >= 0 && Number(top) < 1);
  await marked.arrayBuffer();
  const pdf = Buffer.from(await (await get(path + "/pdf")).arrayBuffer());
  assert.equal(pdf.toString("ascii", 0, 4), "%PDF");
  assert.equal(createHash("sha256").update(pdf).digest("hex"), sha256);

  const selector = '.inline-citation[data-position="' + position + '"]';
  await browser.send("Page.navigate", { url: origin + "/?project=" + project + "&question=" + question });
  await until(() => browser.evaluate(`location.search.includes(${JSON.stringify(question)}) &&
    !!document.querySelector(${JSON.stringify(selector)})`), "Archived citation button did not appear");
  await browser.evaluate(`document.querySelector(${JSON.stringify(selector)}).click()`);
  await until(() => browser.evaluate(`document.querySelector('#preview')?.naturalWidth > 0 &&
    !document.querySelector('#viewer').hidden && document.querySelector('#preview-location').hidden`),
  "The viewer did not highlight the original page");
  const locator = await browser.evaluate("document.querySelector('#locator').textContent");
  assert.ok(locator.includes("PDF 第 " + page + " 页"));
  if (row !== undefined) assert.ok(locator.includes("第 " + row + " 行 · 第 " + column + " 列"));

  const link = origin + "/?preview=" + question + "&ref=" + reference;
  await browser.send("Page.navigate", { url: link });
  await until(() => browser.evaluate(`document.body.classList.contains('citation-view') &&
    document.querySelector('#preview')?.naturalWidth > 0 && document.querySelector('#preview-location').hidden`),
  "The original Codex citation URL did not open");
  return { label: test.label, link, page, row, column, highlightTop: Number(top), sha256Verified: true };
}

let browser, profile;
try {
  const cases = JSON.parse((await readFile(caseFile, "utf8")).replace(/^\uFEFF/, ""));
  assert.ok(Array.isArray(cases) && cases.length > 0, "No archived citation cases are registered");
  await until(async () => {
    const ready = await (await get("/api/ready")).json();
    return ready.version === version;
  }, "The upgraded viewer did not become ready");
  const browserPath = [process.env.ProgramFiles, process.env["ProgramFiles(x86)"], process.env.LOCALAPPDATA]
    .filter(Boolean).flatMap(dir => [join(dir, "Google", "Chrome", "Application", "chrome.exe"),
      join(dir, "Microsoft", "Edge", "Application", "msedge.exe")]).find(existsSync);
  assert.ok(browserPath, "Chrome or Edge is required to check the citation interface");
  profile = await mkdtemp(join(tmpdir(), "easyrag-viewer-regression-"));
  browser = await browserSession(browserPath, profile);
  for (const test of cases) report.cases.push(await checkCitation(browser, test));
  report.status = "passed";
} catch (error) {
  report.status = "failed";
  report.error = String(error);
  process.exitCode = 1;
} finally {
  browser?.close();
  if (profile) {
    await pause(400);
    await rm(profile, { recursive: true, force: true, maxRetries: 3 }).catch(() => {});
  }
  await writeFile(reportFile, JSON.stringify(report, null, 2) + "\n");
  console.log(JSON.stringify(report));
}
