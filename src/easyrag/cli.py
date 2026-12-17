"""EasyRAG command-line entry point."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sqlite3
import sys

from . import __version__
from .index import Index
from .retrieval import PROFILES, search_interactive
from .sources import SOURCE_KINDS


def make_parser():
    parser = argparse.ArgumentParser(prog="easyrag", description=__doc__)
    parser.add_argument("--home", type=Path, help="Path for EasyRAG data (also EASYRAG_HOME)")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    updates = sub.add_parser("updates", help="Control managed Windows software updates")
    updates.add_argument("action", choices=("status", "auto", "off", "check"))
    source = sub.add_parser("add-source", help="Register a read-only data source")
    source.add_argument("name")
    source.add_argument("kind", choices=sorted(SOURCE_KINDS))
    source.add_argument("path")
    source.add_argument("--linked-base")
    source.add_argument("--layout-dir", help="Use Docling JSON exports matched by original PDF hash")
    sub.add_parser("discover", help="Find existing local libraries from application settings")
    connect = sub.add_parser("connect", help="Identify, register and index local libraries and exported files")
    connect.add_argument("paths", nargs="*", type=Path)
    connect.add_argument("--discover", action="store_true", help="List discovered candidates without connecting them")
    connect.add_argument("--linked-base", type=Path, help="Local folder holding the selected bibliography's PDFs")
    refresh = sub.add_parser("refresh", help="Incrementally index a registered source")
    refresh.add_argument("name")
    refresh.add_argument("--force", action="store_true")
    refresh.add_argument("--limit", type=int, help="Bound the scan for a smoke test; it never removes missing entries")
    refresh.add_argument("--pdf-parser", choices=("layout", "pdfium"),
                         help="Override the source parser (default: reuse existing policy)")
    tables = sub.add_parser("index-tables", help="Build the original PDF table index for existing sources")
    tables.add_argument("--source", action="append", default=[])
    tables.add_argument("--workers", type=int, default=4)
    tables.add_argument("--layouts-only", action="store_true", help="Reuse the original tables and prepare cross-page and grouped layouts")
    remove = sub.add_parser("remove-source", help="Remove one source and its derived index")
    remove.add_argument("name")
    status = sub.add_parser("status")
    status.add_argument("--check-files", action="store_true", help="Check sizes and timestamps within the source scope")
    review = sub.add_parser("check-review", help="Check a final numeric-citation MD, HTML or DOCX after layout")
    review.add_argument("path", type=Path, nargs="+")
    review.add_argument("--citations", type=Path, help="Check citation groups, page links and bibliography against citations.json")
    ocr = sub.add_parser("import-pages", help="Import a version-checked page evidence manifest")
    ocr.add_argument("manifest", type=Path)
    vectors = sub.add_parser("embed", help="Build optional offline embeddings from a local model directory")
    vectors.add_argument("model_path", type=Path)
    vectors.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    vectors.add_argument("--batch", type=int, default=16)
    vectors.add_argument("--prompt", choices=("plain", "qwen", "octen"), default="plain")
    ollama = sub.add_parser("embed-ollama", help="Embed with a model installed on a loopback Ollama server")
    ollama.add_argument("model")
    ollama.add_argument("--endpoint", default="http://127.0.0.1:11434")
    ollama.add_argument("--prompt", choices=("plain", "qwen", "octen"), default="plain")
    ollama.add_argument("--batch", type=int, default=32)
    find = sub.add_parser("search")
    find.add_argument("query")
    find.add_argument("--profile", choices=("auto", *PROFILES), default="auto")
    find.add_argument("--limit", type=int, default=10)
    find.add_argument("--source", action="append", default=[])
    find.add_argument("--variant", action="append", default=[])
    find.add_argument("--document-id", action="append", default=[], help="Search only these indexed documents")
    find.add_argument("--evidence-per-document", type=int, help="Return 1–8 spans per paper")
    find.add_argument("--balance-sources", action="store_true", help="Divide the result budget across sources")
    find.add_argument("--table-query", help="Prioritize PDF table pages using their row and column terms")
    brief = sub.add_parser("brief", help="Prepare a compact verified-page lookup for the first agent turn")
    brief.add_argument("query")
    brief.add_argument("--focus", choices=("auto", "abstract", "methods", "table", "best"), default="auto")
    brief.add_argument("--profile", choices=("auto", *PROFILES), default="auto")
    brief.add_argument("--source", action="append", default=[])
    brief.add_argument("--variant", action="append", default=[])
    brief.add_argument("--limit", type=int, default=3)
    document = sub.add_parser("document", help="Inspect a paper's outline and page coverage")
    document.add_argument("document_id")
    read = sub.add_parser("read")
    read.add_argument("evidence_id")
    read.add_argument("--context", type=int, default=1)
    page = sub.add_parser("read-page")
    page.add_argument("document_id")
    page.add_argument("physical_page", type=int)
    page.add_argument("--tables", action="store_true")
    cell = sub.add_parser("read-cell", help="Read table, row and column on an original page")
    cell.add_argument("document_id")
    cell.add_argument("physical_page", type=int)
    cell.add_argument("table", type=int)
    cell.add_argument("row", type=int)
    cell.add_argument("column", type=int)
    cite = sub.add_parser("cite", help="Create a source-checked citation packet")
    cite.add_argument("evidence_ids", nargs="+")
    workspace = sub.add_parser("workspace", help="Open the local research workspace")
    workspace.add_argument("--port", type=int, default=8743)
    workspace.add_argument("--no-open", action="store_true", help="Print the URL without opening a browser")
    workspace.add_argument("--reader", action="store_true", help="Run the sign-in evidence reader")
    sub.add_parser("mcp", help="Run the local stdio MCP server")
    resident = sub.add_parser("resident", help="Run a shared read-only MCP service on loopback")
    resident.add_argument("--port", type=int, default=8744)
    knowledge = sub.add_parser("knowledge-sync", help="Extract and merge claims with a local Ollama model")
    knowledge.add_argument("--source", action="append", default=[], help="Repeat to restrict sources")
    knowledge.add_argument("--model", default="qwen3.5:4b")
    knowledge.add_argument("--force", action="store_true", help="Reprocess unchanged passages too")
    mode = knowledge.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="Leave automatic update settings unchanged")
    mode.add_argument("--disable", action="store_true", help="Disable refresh updates without deleting claims")
    return parser


def main(argv=None):
    parser = make_parser()
    a = parser.parse_args(argv)
    if a.command == "updates":
        from . import updater

        try:
            data = updater.check() if a.action == "check" else updater.configure(a.action)
            print(json.dumps(data, ensure_ascii=False, indent=2))
            return 0
        except (OSError, ValueError, RuntimeError) as error:
            parser.exit(2, f"EasyRAG: {error}\n")
    index = Index(a.home)
    try:
        if a.command == "check-review":
            from .review_check import check_delivery, check_file

            result = (check_file(a.path[0], a.citations) if len(a.path) == 1
                      else check_delivery(a.path, a.citations))
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result["passed"] else 1
        if a.command == "add-source":
            data = index.add_source(a.name, a.kind, a.path, a.linked_base, a.layout_dir)
        elif a.command == "discover":
            from .onboarding import discover_sources

            data = {"sources": [item.result() for item in discover_sources()]}
        elif a.command == "connect":
            from .onboarding import connect_sources

            if a.discover and a.paths:
                raise ValueError("Use --discover to list only, then connect the chosen paths separately")
            if a.linked_base and len(a.paths) != 1:
                raise ValueError("--linked-base is for one explicitly selected library")
            data = connect_sources(index, a.paths, discover=a.discover or not a.paths, linked_base=a.linked_base)
        elif a.command == "refresh":
            data = index.refresh(a.name, a.force, a.limit, pdf_parser=a.pdf_parser)
        elif a.command == "knowledge-sync":
            from .knowledge_sync import disable, sync

            data = (disable(index, a.source) if a.disable else
                    sync(index, a.source, a.model, auto=not a.once, force=a.force))
        elif a.command == "index-tables":
            from .table_index import build_table_index, build_table_layouts

            data = ({} if a.layouts_only else build_table_index(index, a.source, workers=a.workers))
            data["layouts"] = build_table_layouts(index, a.source, workers=a.workers)
        elif a.command == "remove-source":
            data = {"removed": index.remove_source(a.name)}
        elif a.command == "embed":
            from .semantic import embed

            data = embed(index, a.model_path, a.device, a.batch, a.prompt)
        elif a.command == "embed-ollama":
            from .semantic import embed_ollama

            data = embed_ollama(index, a.model, a.endpoint, a.prompt, a.batch)
        elif a.command == "status":
            data = index.status(check_files=a.check_files)
        elif a.command == "import-pages":
            from .page_evidence import import_page_layers

            data = import_page_layers(index, a.manifest)
        elif a.command == "brief":
            from .brief import prepare

            data = prepare(index, a.query, focus=a.focus, profile=a.profile, sources=a.source,
                           variants=a.variant, limit=a.limit)
        elif a.command == "search":
            data = search_interactive(index, a.query, a.profile, a.limit, a.source, a.variant,
                          evidence_per_document=a.evidence_per_document, document_ids=a.document_id,
                          balance_sources=a.balance_sources, table_query=a.table_query)
        elif a.command == "document":
            data = index.document(a.document_id)
        elif a.command == "read":
            data = index.read(a.evidence_id, a.context)
        elif a.command == "read-page":
            data = index.read_page(a.document_id, a.physical_page, a.tables)
        elif a.command == "read-cell":
            data = index.read_cell(a.document_id, a.physical_page, a.table, a.row, a.column)
        elif a.command == "cite":
            data = index.cite(a.evidence_ids)
        elif a.command == "workspace":
            from .workspace_http import serve

            serve(index, a.port, open_browser=not a.no_open, reader=a.reader)
            return 0
        elif a.command == "resident":
            from .agent_tools import serve_resident

            serve_resident(index, a.port)
            return 0
        else:
            from .fast_index import load_numpy

            # Initialize the native library before the Windows stdio event loop
            # starts worker threads. SQLite still loads the index on demand.
            load_numpy()
            from .server import create_server

            from . import updater

            managed = (sys.platform == "win32" and updater.TRUSTED_KEY_B64 and
                       os.environ.get("EASYRAG_UPDATE_HEALTH") != "1" and os.environ.get("LOCALAPPDATA") and
                       (Path(os.environ["LOCALAPPDATA"]) / "EasyRAG-Plugin" / "marketplace" /
                        ".easyrag-managed").is_file())
            with updater.session_lease() if managed else nullcontext():
                if managed:
                    updater.start_background()
                create_server(index).run(transport="stdio")
            return 0
        print(json.dumps(data, ensure_ascii=False, indent=2))
        failed = a.command in {"refresh", "connect"} and data["error_count"]
        return 1 if failed or (a.command == "knowledge-sync" and data.get("failures")) else 0
    except (ValueError, OSError, RuntimeError, sqlite3.Error) as error:
        parser.exit(2, f"EasyRAG: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
