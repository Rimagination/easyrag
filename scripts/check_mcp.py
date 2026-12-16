"""Exercise an installed EasyRAG plugin from its actual MCP manifest."""

import argparse
import asyncio
from base64 import b64decode
import json
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def run(root: Path, source: str, query: str | None, expected_page: int | None,
              expected_pdf: str | None, expected_model: str | None, render_out: Path | None,
              semantic_retry: bool):
    config = json.loads((root / ".mcp.json").read_text(encoding="utf-8-sig"))["mcpServers"]["easyrag"]
    params = StdioServerParameters(command=config["command"], args=config["args"],
                                   cwd=root / config.get("cwd", "."), env=config.get("env"))
    async with stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await session.initialize()

            async def call(name, args):
                result = await session.call_tool(name, args)
                if result.isError:
                    raise RuntimeError(f"{name}: {result.content[0].text}")
                return result.structuredContent

            descriptions = (await session.list_tools()).tools
            tools = [tool.name for tool in descriptions]
            state = await call("easyrag_status", {})
            coverage = next(item for item in state["sources"] if item["name"] == source)
            assert coverage["documents"], state
            assert {"easyrag_document", "easyrag_read_page", "easyrag_render_page"} <= set(tools)
            if expected_model:
                assert state["embedding"]["model"] == expected_model, state["embedding"]
            result = {"tools": tools, "documents": state["documents"], "embedding": state["embedding"],
                      "source_coverage": {key: coverage[key] for key in
                                          ("pdf_files", "pdf_pages", "pages_requiring_ocr", "embedded_evidence")}}
            if query:
                request = {"query": query, "sources": [source], "limit": 10}
                search = await call("easyrag_search", request)
                if expected_model:
                    assert search["profile"] == "hybrid" and not search.get("warning"), search
                hit = next(
                    item for document in search["documents"] for item in document["evidence"]
                    if (not expected_pdf or Path(item["locator"].get("path") or "").name.startswith(expected_pdf))
                    and (expected_page is None or item["locator"]["physical_page"] == expected_page)
                )
                evidence = await call("easyrag_read", {"evidence_id": hit["evidence_id"]})
                doc_id = hit["document_id"]
                info = await call("easyrag_document", {"document_id": doc_id})
                scoped = await call("easyrag_search", {**request, "document_ids": [doc_id], "evidence_per_document": 6})
                assert [document["document_id"] for document in scoped["documents"]] == [doc_id]
                if expected_model:
                    assert scoped["profile"] == "hybrid" and not scoped.get("warning"), scoped
                page = evidence["locator"]["physical_page"]
                if page is not None:
                    original = await call("easyrag_read_page", {"document_id": doc_id, "physical_page": page})
                    assert original["source_state"] == info["source_state"] == "same_version"
                    assert hit["evidence_id"] in {item["evidence_id"] for item in original["evidence"]}
                    assert any(item["locator"]["physical_page"] == page
                               for item in scoped["documents"][0]["evidence"])
                    if render_out:
                        rendered = await session.call_tool("easyrag_render_page",
                                                           {"document_id": doc_id, "physical_page": page})
                        assert not rendered.isError, rendered.content
                        locator = json.loads(next(item.text for item in rendered.content if item.type == "text"))
                        assert locator["physical_page"] == page and locator["source_state"] == "same_version"
                        assert locator["file_sha256"] == evidence["locator"]["file_sha256"]
                        picture = next(item for item in rendered.content if item.type == "image")
                        image = b64decode(picture.data, validate=True)
                        assert picture.mimeType == "image/png" and image.startswith(b"\x89PNG\r\n\x1a\n")
                        render_out.write_bytes(image)
                        result["page_image_verified"] = True
                citation = await call("easyrag_cite", {"evidence_ids": [hit["evidence_id"]]})
                assert citation["all_pdf_versions_available"] and not citation["missing_evidence_ids"]
                result.update(title=info["title"], physical_page=page, document_pages=info["physical_pages"],
                              outline_entries=len(info["outline"]), profile=scoped["profile"],
                              printed_label=evidence["locator"].get("page_label"),
                              page_verified=page is not None, scoped_search_verified=True, citation_verified=True)
                if semantic_retry:
                    assert "easyrag_retry_semantic" in tools
                    search_tool = next(tool for tool in descriptions if tool.name == "easyrag_search")
                    assert "ui" not in (search_tool.meta or {})
                    filters = {**request, "document_ids": [doc_id], "variants": ["retrieval evidence"],
                               "evidence_per_document": 1}
                    lexical_result = await session.call_tool("easyrag_search", {**filters, "profile": "balanced"})
                    assert not lexical_result.isError and "ui" not in (lexical_result.meta or {})
                    lexical = lexical_result.structuredContent
                    replay = lexical["semantic_retry"]
                    assert lexical["profile"] == "balanced" and all(replay[key] == value for key, value in filters.items())
                    automatic = await call("easyrag_search", filters)
                    assert automatic["profile"] == "hybrid" and automatic["keyword_retry"] == replay
                    upgraded = await call("easyrag_retry_semantic", {"request": replay})
                    while upgraded["status"] == "preparing":
                        upgraded = await call("easyrag_retry_semantic", {"request": replay, "job_id": upgraded["job_id"]})
                    assert upgraded["status"] == "ready", upgraded
                    found = upgraded["search"]
                    assert found["query"] == query and found["profile"] == "hybrid", found
                    assert [doc["document_id"] for doc in found["documents"]] == [doc_id]
                    assert len(found["documents"][0]["evidence"]) == 1
                    assert (await call("easyrag_search", {**filters, "profile": "balanced"}))["semantic_retry"] == replay
                    result.update(semantic_retry_verified=True, setup_model=upgraded["model"])
            print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plugin", type=Path)
    parser.add_argument("--source", required=True)
    parser.add_argument("--query")
    parser.add_argument("--expected-page", type=int)
    parser.add_argument("--expected-pdf", help="Expected PDF filename prefix")
    parser.add_argument("--expected-model")
    parser.add_argument("--render-out", type=Path, help="Save and validate the original page image from MCP")
    parser.add_argument("--semantic-retry", action="store_true", help="Verify keyword scope and retry an existing model")
    args = parser.parse_args()
    asyncio.run(run(args.plugin.resolve(strict=True), args.source, args.query, args.expected_page,
                    args.expected_pdf, args.expected_model, args.render_out, args.semantic_retry))
