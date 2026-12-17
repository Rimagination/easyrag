"""Exercise the installed Codex cache, never a working library. Run from the developer environment."""
import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from build_release import payload


async def run(root, host, env, report):
    version, expected = payload()
    package = host / "plugins/cache/easyrag-local/easyrag" / version
    for name, data in expected.items():
        if name.startswith("marketplace/plugins/easyrag/") and not name.endswith(".mcp.json"):
            assert (package / name.removeprefix("marketplace/plugins/easyrag/")).read_bytes() == data, name
    cfg = json.loads((package / ".mcp.json").read_text("utf8"))["mcpServers"]["easyrag"]
    exe = Path(cfg["command"])
    assert exe.is_absolute() and exe.is_file() and cfg["args"] == ["-I", "-X", "utf8", "-m", "easyrag.cli", "mcp"]
    assert (exe.parent.parent / "Lib/site-packages/easyrag").is_dir()
    for name, data in expected.items():
        if name.startswith("marketplace/plugins/easyrag/src/"):
            assert (exe.parent.parent / "Lib/site-packages" / name.split("/src/")[1]).read_bytes() == data, name
    env.update(cfg["env"])
    assert env["EASYRAG_HOME"] == str(root / "data")
    params = StdioServerParameters(command=str(exe), args=cfg["args"], cwd=package, env=env)
    report.update(version=version, installed_files_match=True)
    t = perf_counter()
    async with stdio_client(params) as (r, w), ClientSession(r, w) as session:
        await session.initialize()

        async def call(name, /, **kw):
            result = await session.call_tool("easyrag_" + name, kw)
            assert not result.isError, (name, result.content[0].text[:240])
            return result.structuredContent

        tools = (await session.list_tools()).tools
        report.update(start_seconds=round(perf_counter() - t, 3),
                      tools={x.name: [x.annotations.readOnlyHint, x.annotations.destructiveHint,
                                      x.annotations.openWorldHint] for x in tools})
        assert not any(None in row for row in report["tools"].values())
        for name in ("easyrag_compare_evidence", "easyrag_outline", "easyrag_read_section", "easyrag_page_coverage"):
            assert report["tools"][name] == [True, False, False], name
        welcome = await call("guide")
        assert (await call("status"))["welcome"] == welcome
        assert list(welcome["options"]) == ["question", "connect", "example", "check"]
        assert (await call("guide", step="skip"))["step"] == "skip"
        assert (await call("guide")) == welcome
        assert (await call("guide", step="question"))["next_step"] == "easyrag_search"
        assert {"zotero", "library"} <= (await call("guide", step="connect"))["options"].keys()
        assert (await call("guide", step="recommend", task="review"))["field"] == "priority"
        assert (await call("guide", step="recommend", task="review", priority="privacy"))["local_only"]
        demo = await call("guide", step="example")
        assert demo["synthetic"] and not (root / "data/index.sqlite").exists()
        report.update(guide_options=list(welcome["options"]), skip_and_reopen=True, no_automatic_index=True)
        query = {"query": demo["query"], "limit": 2,
                 "variants": ["delayed recall"], "balance_sources": True, "evidence_per_document": 1}
        for accept in (False, True):
            empty = await call("search", profile="balanced", **query)
            assert empty["status"] == "choose_source" and "semantic_retry" not in empty
            preview = await call("preview_source", kind="example", replay_id=empty["onboarding"]["replay_id"])
            assert preview["pdfs"] == 20
            start = perf_counter()
            for _ in range(45):
                outcome = await call("connect_source", preview_id=preview["preview_id"], confirmed=accept)
                if outcome["status"] != "indexing":
                    break
                await asyncio.sleep(0.1)
            if not accept:
                assert outcome["status"] == "cancelled" and not (root / "data/index.sqlite").exists()
                report.update(declined_without_index=True)
        assert outcome["status"] == "ready", outcome["status"]
        elapsed = round(perf_counter() - start, 3)
        switch = await call("guide", step="connect")
        assert switch["confirmation_required"] and switch["next_step"] == "easyrag_disconnect_source"
        report.update(demo_switch_guard=True)
        search = outcome["search"]
        assert search["profile"] == "balanced"
        assert all(search["semantic_retry"][k] == v for k, v in query.items())
        src = outcome["sources"][0]["source"]
        assert search["semantic_retry"]["sources"] == [src]
        ev = search["documents"][0]["evidence"][0]
        assert ev["locator"]["physical_page"] == 2 and "37%" in ev["quote"] and "25%" in ev["quote"] and ev["metadata"]["synthetic"]
        assert outcome["sources"][0]["indexed"] == 20
        report.update(index_replay_seconds=elapsed, indexed=20,
                      first_page=2, value="37%", filters=True)
        read = await call("read_page", document_id=ev["document_id"], physical_page=2)
        assert any(item["evidence_id"] == ev["evidence_id"] for item in read["evidence"])
        img = await session.call_tool("easyrag_render_page", {"document_id": ev["document_id"], "physical_page": 2})
        assert any(getattr(x, "mimeType", "") == "image/png" for x in img.content)
        report.update(original_read=True, png=True)
        comparison = await call("compare_evidence", question="delayed recall score",
                                studies=["Linden", "Study Unit 02"], retry_studies=[1], sources=[src])
        # Sample onboarding records carry metadata.synthetic and must never
        # become research evidence, even in an explicit follow-up request.
        assert not comparison["passages"] and comparison["missing_studies"] == [1], comparison
        report.update(comparison_excludes_demo=True)
        samples = []
        for _ in range(12):
            start = perf_counter()
            check = await call("search", profile="balanced", **query)
            samples.append(round(1000 * (perf_counter() - start), 1))
            assert check["documents"][0]["evidence"][0]["evidence_id"] == ev["evidence_id"]
        report["repeat_search_ms"] = samples
        missing = await call("retry_semantic", request=search["semantic_retry"], allow_download=True)
        assert missing["reason"] == "download_preview_required"
        report["unchecked_download_rejected"] = True
        pdf = root / "data/examples/practice-01.pdf"
        original = hashlib.sha256(pdf.read_bytes()).digest()
        assert (await call("disconnect_source", name=src))["status"] == "confirmation_required"
        assert (await call("disconnect_source", name=src, confirmed=True))["removed"]
        assert original == hashlib.sha256(pdf.read_bytes()).digest()
        report["disconnect_preserved_pdf"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path, help="Isolated CODEX_HOME with candidate installed")
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    host = args.host.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        env = {k: v for k, v in os.environ.items()
               if k.upper() in ("SYSTEMROOT", "SYSTEMDRIVE", "COMSPEC", "WINDIR", "PATHEXT", "PATH", "PROGRAMFILES")}
        env.update(TEMP=tmp, TMP=tmp, HOME=tmp, USERPROFILE=tmp, LOCALAPPDATA=str(root / "local"),
                   APPDATA=str(root / "roaming"), EASYRAG_HOME=str(root / "data"), CODEX_HOME=str(host),
                   HF_HUB_OFFLINE="1", UV_OFFLINE="1")
        cmd = ["codex.exe", "plugin", "list", "--marketplace", "easyrag-local", "--json"]
        market = json.loads(subprocess.check_output(cmd, env=env))
        assert any(x["pluginId"] == "easyrag@easyrag-local" and x["enabled"] and
                   x["version"] == payload()[0] for x in market["installed"])
        result = {}
        asyncio.run(run(root, host, env, result))
        args.report.write_text(json.dumps(result, indent=2), encoding="utf8")
        print(json.dumps({**result, "tools": len(result["tools"])}))


if __name__ == "__main__":
    main()
