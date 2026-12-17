import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from easyrag.documents import Block, Document, parse_file
from easyrag.index import Index, digest_file
from easyrag.page_evidence import import_page_layers
from easyrag.retrieval import search, search_interactive
from easyrag.semantic import BackendUnavailable, _blob, _embed, query_embeddings, vector_hits


class IndexTest(unittest.TestCase):
    def test_coarse_clock_equal_stamp_invalidates_only_changed_evidence(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        folder = root / "papers"
        folder.mkdir()
        first, second = folder / "a.md", folder / "b.md"
        first.write_bytes(b"Original finding A.")
        second.write_bytes(b"Unchanged finding.")
        index = Index(root / "index")
        index.add_source("papers", "folder", str(folder))
        index.refresh("papers")
        with index.connect() as db:
            old = dict(db.execute("SELECT quote,id FROM evidence"))
        stamp = first.stat()
        first.write_bytes(b"Original finding B.")
        os.utime(first, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        self.assertEqual(first.stat().st_mtime_ns, stamp.st_mtime_ns)
        self.assertEqual(first.stat().st_size, stamp.st_size)
        with patch("easyrag.index.needs_content_check", return_value=True):
            check = index.status(check_files=True)["sources"][0]["file_check"]
            self.assertEqual(check, {"changed_or_touched": 1, "unavailable": 0})
            with patch("easyrag.index.parse_file", wraps=parse_file) as parse:
                report = index.refresh("papers")
                self.assertEqual((report["indexed"], report["unchanged"]), (1, 1))
                self.assertEqual(index.refresh("papers")["unchanged"], 2)
                parse.assert_called_once_with(first.resolve())
            with index.connect() as db:
                now = dict(db.execute("SELECT quote,id FROM evidence"))
            self.assertEqual(now["Unchanged finding."], old["Unchanged finding."])
            self.assertIn("Original finding B.", now)
            self.assertNotIn(old["Original finding A."], now.values())
        with patch("easyrag.index.needs_content_check", return_value=False), \
                patch("easyrag.index.digest_file") as digest:
            self.assertEqual(index.refresh("papers")["unchanged"], 2)
            index.status(check_files=True)
            digest.assert_not_called()

    def test_coarse_clock_rewrite_during_parse_rolls_back(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        path = root / "a.md"
        path.write_bytes(b"Version A.")
        index = Index(root / "index")
        index.add_source("paper", "file", str(path))
        index.refresh("paper")
        path.write_bytes(b"Version B.")

        def change_during_parse(p):
            stamp = p.stat()
            parsed = parse_file(p)
            p.write_bytes(b"Version C.")
            os.utime(p, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            return parsed

        with patch("easyrag.index.needs_content_check", return_value=True), \
                patch("easyrag.index.parse_file", side_effect=change_during_parse):
            result = index.refresh("paper")
        self.assertEqual(result["error_count"], 1)
        self.assertIn("modified during indexing", result["errors"][0]["error"])
        with index.connect() as db:
            self.assertEqual(db.execute("SELECT quote FROM evidence").fetchone()[0], "Version A.")

    def test_mixed_font_table_keeps_treatment_and_dimension_on_same_row(self):
        from types import SimpleNamespace
        from easyrag.pdf_tables import _align_baselines, table_stub_columns

        def glyph(text, top, font):
            return dict(text=text, top=top, bottom=top+10, y1=200-top, y0=190-top, height=10,
                        fontname=font, matrix=(1, 0, 0, 1, 0, 150), upright=True, doctop=top)
        chars = [glyph("有", 42, "regular"), *(glyph(c, 50.3, "broken") for c in "25.1%")]
        page = SimpleNamespace(chars=chars, filter=lambda f: SimpleNamespace(chars=list(filter(f, chars))))
        fixed = _align_baselines(page)
        for char in fixed.chars:
            self.assertAlmostEqual(char["top"], 42)
        self.assertEqual(chars[-1]["top"], 50.3)
        headers = ["厚度/mm", "是否覆盖", "湿度"]
        rows = [["3", "有", "25.1%"], ["3", "无", "21.2%"], ["4", "无", "23.1%"]]
        self.assertEqual(table_stub_columns(rows, headers), 2)
        self.assertEqual(table_stub_columns([*rows, rows[1]], headers), 0)

    def test_touch_preserves_vectors_but_content_change_invalidates_them(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        source = root / "report.md"
        source.write_text("Recall accuracy was 25%.", encoding="utf-8")
        index = Index(root / "index")
        index.add_source("notes", "file", str(source))
        index.refresh("notes")
        _embed(index, "model", "digest", "cpu", {}, 4, lambda texts: [[1, 0] for _ in texts], (), ())
        evidence_id = search(index, "accuracy", "balanced")["documents"][0]["evidence"][0]["evidence_id"]
        stamp = source.stat()
        os.utime(source, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 2_000_000_000))
        with patch("easyrag.index.parse_file", wraps=parse_file) as parse:
            self.assertEqual(index.refresh("notes")["unchanged"], 1)
            parse.assert_not_called()
        with index.connect() as db:
            row = db.execute("SELECT stat_ns, embedding FROM documents d JOIN evidence e ON d.id=e.document_id "
                             "JOIN vectors v ON v.evidence_id=e.id WHERE e.id=?", (evidence_id,)).fetchone()
            self.assertEqual(tuple(row), (source.stat().st_mtime_ns, _blob([1, 0])))
        source.write_text("Recall accuracy was 37%.", encoding="utf-8")
        self.assertEqual(index.refresh("notes")["indexed"], 1)
        self.assertEqual(index.status()["embedding"]["pending_evidence"], 1)
        self.assertEqual(index.cite([evidence_id])["missing_evidence_ids"], [evidence_id])

    def test_auto_fallback_keeps_translation_and_scope_on_either_language_failure(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        index = Index(root / "index")
        for name in ("selected", "other"):
            source = root / f"{name}.md"
            source.write_text(f"Delayed recall accuracy for {name}.", encoding="utf-8")
            index.add_source(name, "file", str(source))
            index.refresh(name)
        _embed(index, str(root / "missing"), "digest", "cpu", {}, 4, lambda texts: [[1, 0] for _ in texts], (), ())
        query, translation = "间隔练习与延迟回忆", "Delayed recall accuracy"
        args = dict(sources=["selected"], variants=[translation, "备用词"], limit=1)
        expected = search(index, query, "balanced", **args)["documents"]
        self.assertEqual([doc["title"] for doc in expected], ["selected"])
        for failed in (query, translation):
            def vectors(db, text, *rest):
                if text == failed:
                    raise BackendUnavailable("offline")
                return []

            with self.subTest(failed=failed), patch("easyrag.semantic.vector_hits", side_effect=vectors):
                result = search(index, query, **args)
                self.assertEqual((result["profile"], result["warning"]), ("balanced", "offline"))
                self.assertEqual(result["documents"], expected)
        # A configured but missing Sentence Transformers directory is also a backend failure.
        result = search(index, query, **args)
        self.assertEqual(result["profile"], "balanced")
        self.assertTrue(result["warning"])
        self.assertEqual(result["documents"], expected)

    def test_metadata_only_author_and_exact_doi_retain_a_readable_lead(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        index = Index(root / "index")
        library = root / "refs.ris"
        library.write_text("".join(
            f"TY  - JOUR\nTI  - Aquatic survey {i+100}\nDO  - 10.8888/river.{i}\n"
            f"AU  - {'Specialson' if i == 42 else 'Smith'}, Tester\n"
            "AB  - Water was sampled monthly.\nER  - \n" for i in range(50)), encoding="utf-8")
        index.add_source("refs", "references", str(library))
        index.refresh("refs")
        for query in ("10.8888/river.42", "Specialson"):
            with self.subTest(query=query):
                docs = search_interactive(index, query, sources=["refs"])["documents"]
                self.assertEqual([doc["title"] for doc in docs], ["Aquatic survey 142"])
                self.assertEqual(docs[0]["match_kind"], "metadata")
                self.assertFalse(docs[0]["has_local_file"])
                hit = docs[0]["evidence"][0]
                self.assertEqual(index.read(hit["evidence_id"])["metadata"]["DOI"], "10.8888/river.42")
                self.assertEqual(search(index, query, sources=["other"])["documents"], [])
                self.assertEqual(search(index, query, document_ids=["0" * 32])["documents"], [])

    def test_interactive_table_query_keeps_mixed_source_profiles(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        index = Index(root / "index")
        for name in ("embedded", "lexical"):
            path = root / f"{name}.md"
            path.write_text(f"Recall accuracy for {name}.", encoding="utf-8")
            index.add_source(name, "file", str(path))
            index.refresh(name)
        _embed(index, "model", "digest", "cpu", {}, 4, lambda texts: [[0, 1] for _ in texts], ["embedded"], ())
        with patch("easyrag.semantic.vector_hits", return_value=[]), \
                patch("easyrag.semantic.query_embedding", return_value=_blob([0, 1])):
            result = search_interactive(index, "Recall accuracy", sources=["embedded", "lexical"], limit=2,
                                        table_query="Recall", balance_sources=True)
        self.assertEqual(result["source_profiles"], {"embedded": "hybrid", "lexical": "balanced"})
        self.assertEqual([doc["title"] for doc in result["documents"]], ["embedded", "lexical"])

    def test_shared_site_id_prefers_the_page_that_also_reports_the_metric(self):
        from easyrag.onboarding import example_pdf

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            papers = root / "papers"
            papers.mkdir()
            fixture = example_pdf(2)
            for site in range(12):
                (papers / f"site-{site}.pdf").write_bytes(
                    fixture.replace(b"Study Unit 02", f"Test R{site:07d}".encode())
                )
            index = Index(root / "data")
            index.add_source("sites", "pdf_folder", str(papers))
            index.refresh("sites", pdf_parser="pdfium")
            for profile in ("balanced", "fast"):
                for field, expected in (("study duration", 2), ("study protocol", 1)):
                    hits = search_interactive(index, f"{field} R0000008", profile=profile, limit=3)
                    item = hits["documents"][0]["evidence"][0]
                    self.assertEqual(item["locator"]["physical_page"], expected)
                    self.assertIn("R0000008", item["quote"])

    def test_batched_ollama_query_preserves_order_and_fingerprint(self):
        state = {"path": "encoder", "fingerprint": "digest", "settings": '{"endpoint":"http://localhost"}'}
        with patch("easyrag.semantic.vector_state", return_value=state), patch(
            "easyrag.semantic._ollama_digest", return_value="digest"
        ) as digest, patch("easyrag.semantic._encode_ollama", return_value=[[1, 0], [0, 1]]) as encode:
            self.assertEqual(query_embeddings(object(), ["原问题", "translation"]), [_blob([1, 0]), _blob([0, 1])])
            digest.assert_called_once_with("http://localhost", "encoder")
            encode.assert_called_once_with("http://localhost", "encoder", ["原问题", "translation"])

    def test_cold_search_encodes_once_and_respects_empty_scope_and_failure(self):
        from threading import Event
        from easyrag.fast_index import ResidentIndex

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "paper.md"
            source.write_text("Evidence of wetland bird richness.", encoding="utf-8")
            index = Index(root / "index")
            index.add_source("birds", "file", str(source))
            index.refresh("birds")
            _embed(index, "fixture", "digest", "cpu", {"endpoint": "http://localhost"}, 2,
                   lambda texts: [[1, 0] for _ in texts], (), ())
            encoding, loading = Event(), Event()
            load = ResidentIndex._load

            def observe(reader, db, sources):
                loading.set()
                self.assertTrue(encoding.wait(3))
                return load(reader, db, sources)

            def encode(endpoint, model, texts):
                encoding.set()
                self.assertTrue(loading.wait(3))
                return [[1, 0] for _ in texts]

            with patch("easyrag.semantic._ollama_digest", return_value="digest"), patch(
                "easyrag.semantic._encode_ollama", side_effect=encode
            ) as calls:
                try:
                    with patch.object(ResidentIndex, "_load", observe):
                        result = search_interactive(index, "湿地鸟类丰富度", sources=["birds"],
                                                    variants=["wetland bird richness"])
                    calls.assert_called_once_with("http://localhost", "fixture", ["湿地鸟类丰富度", "wetland bird richness"])
                    self.assertEqual(result["profile"], "hybrid")
                    self.assertEqual(result["documents"][0]["title"], "paper")
                finally:
                    index.resident.close()
                calls.reset_mock()
                calls.side_effect = BackendUnavailable("offline")
                for scope in ("missing", "birds"):
                    reader = Index(index.home)
                    try:
                        result = search_interactive(reader, "bird richness", sources=[scope])
                        self.assertEqual(result["profile"], "balanced")
                        if scope == "missing":
                            calls.assert_not_called()
                        else:
                            calls.assert_called_once()
                            self.assertIn("offline", result["warning"])
                            self.assertTrue(result["documents"])
                    finally:
                        if reader.resident:
                            reader.resident.close()

    def test_resident_vectors_respect_scope_and_index_refresh(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            index = Index(root / "index")
            for name in ("here", "there"):
                source = root / f"{name}.md"
                source.write_text(f"Evidence from {name} with a recall measurement.", encoding="utf-8")
                index.add_source(name, "file", str(source))
                index.refresh(name)
            _embed(index, "existing-test-model", "model-hash", "cpu", {}, 4,
                   lambda texts: [[0, 1] if text.startswith("here") else [1, 0] for text in texts], (), ())
            try:
                self.assertTrue(index.warm_search(["here"]))
                with index.connect() as db:
                    hits = vector_hits(db, "query", 2, ["here"], embedding=_blob([1, 0]))
                    self.assertEqual([hit["title"] for hit in hits], ["here"])
                    self.assertAlmostEqual(hits[0]["distance"], 1)
                    snapshot = index.resident.get(db, ["here"])
                    self.assertFalse(snapshot.papers)
                    here = hits[0]["document_id"]
                    paper = snapshot.paper(db, here)
                    self.assertIs(snapshot.paper(db, here), paper)
                    self.assertIn(here, snapshot.papers)
                with index.connect(write=True) as db:
                    db.execute("UPDATE vectors SET embedding=?", (_blob([1, 0]),))
                with index.connect() as db:
                    self.assertIsNone(index.resident.get(db, ["here"]))
                    hits = vector_hits(db, "query", 2, ["here"], embedding=_blob([1, 0]))
                    self.assertAlmostEqual(hits[0]["distance"], 0)
                self.assertTrue(index.warm_search(["here"]))
                with index.connect() as db:
                    self.assertIsNotNone(index.resident.get(db, ["here"]))
                    self.assertIsNone(index.resident.get(db, ["there"]))
                with patch.object(index.resident, "_memory_budget", return_value=1):
                    self.assertFalse(index.warm_search())
                    self.assertIsNone(index.resident.snapshot)
                with index.connect(write=True) as db:
                    db.execute("UPDATE vectors SET embedding=? WHERE rowid=(SELECT max(rowid) FROM vectors)",
                               (_blob([0, 0, 1]),))
                self.assertFalse(index.warm_search(["here", "there"]))
                self.assertIsNone(index.resident.snapshot)
                self.assertFalse(index.warm_search())
            finally:
                if index.resident:
                    index.resident.close()

    def test_follow_up_checks_only_the_candidates_and_preserves_scope(self):
        question = "recall accuracy after practice"
        doc_id = "a" * 32
        abstract = {"kind": "paragraph", "section_path": ["Abstract"], "quote": "Recall accuracy after practice.",
                    "evidence_id": "abstract"}
        body = {**abstract, "section_path": ["Results"], "evidence_id": "body"}
        with TemporaryDirectory() as temporary:
            index = Index(temporary)
            original = {"profile": "hybrid", "documents": [{"document_id": doc_id, "evidence": [abstract]}]}
            supplement = {"profile": "deep", "documents": [{"document_id": doc_id, "evidence": [body]}]}
            with patch("easyrag.retrieval.search", side_effect=[original, supplement]) as backend:
                result = search_interactive(index, question, "hybrid", sources=["project"])
            self.assertEqual(backend.call_args.kwargs["sources"], ["project"])
            self.assertEqual(backend.call_args.kwargs["document_ids"], [doc_id])
            self.assertEqual(backend.call_args.args[1], question)
            self.assertTrue(result["evidence_follow_up"]["body_match"])
            self.assertEqual(result["documents"][0]["evidence"][0]["evidence_id"], "body")

    def test_multi_field_search_keeps_study_evidence_together_and_obeys_scope(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            library = root / "library"
            other = root / "other"
            library.mkdir()
            other.mkdir()
            method = "# Experimental design\n\nWe established spaced, massed and control groups.\n"
            results = "# Results\n\nMean recall accuracy was 34%.\n\nResponse time was 12.\n"
            (library / "Classroom memory experiment.md").write_text(
                "# Abstract\n\nResponse time was higher.\n\n" + method + results, encoding="utf-8",
            )
            (library / "Classroom observations.md").write_text(
                method + "# Results\n\nRecall accuracy was 47%.\n\n"
                "# Introduction\n\nAccording to another study, response time was 12.\n\n"
                "# References\n\nResponse time in classrooms.\n",
                encoding="utf-8",
            )
            (other / "Outside scope.md").write_text(method + results + "\nOther source.\n", encoding="utf-8")
            index = Index(root / "index")
            for source, directory in (("library", library), ("other", other)):
                index.add_source(source, "folder", str(directory))
                index.refresh(source)
            fields = [
                {"query": "spaced massed control groups",
                 "anchors": [["spaced"], ["massed"], ["control"]], "prefer_methods": True},
                {"query": "recall accuracy", "anchors": [["recall accuracy"]]},
                {"query": "response time", "anchors": [["response time"]]},
            ]
            result = search(index, "classroom experiments on memory", "balanced",
                            sources=("library",), fields=fields)
            complete, partial = result["documents"]
            self.assertEqual(complete["title"], "Classroom memory experiment")
            self.assertEqual([hit["matched_groups"] for hit in complete["field_matches"]], [3, 1, 1])
            self.assertEqual([hit["matched_groups"] for hit in partial["field_matches"]], [3, 1, 0])
            self.assertEqual({span["document_id"] for span in complete["evidence"]}, {complete["document_id"]})
            self.assertEqual({span["source"] for d in result["documents"] for span in d["evidence"]}, {"library"})
            richness = index.read(complete["field_matches"][2]["evidence_ids"][0], context=0)
            self.assertEqual(richness["section"], "Results")
            self.assertEqual(result["field_follow_up"]["library_fields"], [3])
            focused = search(index, "classroom experiments on memory", "balanced", limit=1,
                             sources=("library",), fields=fields, evidence_per_document=1)
            self.assertEqual(focused["field_follow_up"]["library_fields"], [])
            self.assertGreaterEqual(sum(focused["field_follow_up"]["local_by_field"]), 2)
            self.assertEqual([hit["matched_groups"] for hit in focused["documents"][0]["field_matches"]], [3, 1, 1])

    def test_bilingual_hybrid_reuses_scope_and_ranks_body_above_bibliography(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            library = root / "papers"
            library.mkdir()
            paper = library / "Classroom memory study.pdf"
            paper.write_bytes(b"placeholder")
            parsed = Document([
                Block("A recall accuracy survey citation", page=8, section="References"),
                Block("Recall accuracy was measured in two groups.", page=3, section="Methods"),
                Block("回忆正确率采用统一测验。", page=4, section="Results"),
            ], pages=8)
            index = Index(root / "index")
            index.add_source("papers", "folder", str(library))
            with patch("easyrag.index.parse_file", return_value=parsed):
                index.refresh("papers")
            with index.connect() as db:
                document_id = db.execute("SELECT id FROM documents").fetchone()[0]
                rows = db.execute("""
                    SELECT e.*, d.title, d.path, d.digest, d.file_sha256, d.metadata
                    FROM evidence e JOIN documents d ON d.id=e.document_id ORDER BY ordinal
                """).fetchall()
            query = "练习后的回忆正确率如何测量？"
            translation = "How was recall accuracy measured in the practice groups?"
            remaining_translation = "How did the study measure recall accuracy?"

            def vectors(db, question, budget, sources, document_ids):
                self.assertEqual(sources, ("papers",))
                self.assertEqual(document_ids, (document_id,))
                return [rows[0], rows[2], rows[1]] if question == query else rows

            with patch("easyrag.semantic.vector_hits", side_effect=vectors) as model:
                result = search(index, query, "hybrid", sources=("papers",), document_ids=(document_id,),
                                variants=[translation, remaining_translation], evidence_per_document=1)
            self.assertEqual([call.args[1] for call in model.call_args_list], [query, translation])
            self.assertEqual(result["query"], query)
            self.assertEqual(result["semantic_variants"], [translation])
            first = result["documents"][0]["evidence"][0]
            self.assertEqual((first["document_id"], first["locator"]["physical_page"]), (document_id, 3))

    def test_native_report_pdf_retains_sections_and_provenance(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "report.pdf"
            pdf = PdfWriter()
            page = pdf.add_blank_page(width=300, height=300)
            font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                     NameObject("/Subtype"): NameObject("/Type1"),
                                     NameObject("/BaseFont"): NameObject("/Helvetica")})
            page[NameObject("/Resources")] = DictionaryObject({
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): pdf._add_object(font)}),
            })
            stream = DecodedStreamObject()
            stream.set_data(
                b"BT /F1 10 Tf 25 270 Td (1 Predicted impacts) Tj ET "
                b"BT /F1 10 Tf 25 240 Td (The site recall accuracy is 35 percent.) Tj ET "
                b"BT /F1 10 Tf 25 210 Td (2 Monitoring results) Tj ET "
                b"BT /F1 10 Tf 25 180 Td (The site recall accuracy is 35 percent.) Tj ET "
            )
            page[NameObject("/Contents")] = pdf._add_object(stream)
            pdf.write(path)
            parsed = parse_file(path)
            passages = [block for block in parsed.blocks if block.kind == "text"]
            self.assertEqual([block.section_path for block in passages],
                             [("1 Predicted impacts",), ("2 Monitoring results",)])
            self.assertTrue(all(block.bbox and block.page == 1 for block in passages))

    def test_headerless_continuation_retains_header_and_value_pages(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            library = root / "library"
            library.mkdir()
            pdf = PdfWriter()
            font = pdf._add_object(DictionaryObject({
                NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }))

            for label, first, last in (("Table 1", 1, 9), ("", 10, 21), ("Table 1 (continued)", 22, 33),
                                       ("Table 2", 34, 42), ("", 1, 12)):
                page = pdf.add_blank_page(width=230, height=300)
                page[NameObject("/Resources")] = DictionaryObject({
                    NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
                })
                content = []

                def put(x, y, text):
                    content.append(f"BT /F1 10 Tf {x} {y} Td ({text}) Tj ET")

                def rule(x0, y0, x1, y1):
                    content.append(f"{x0} {y0} m {x1} {y1} l S")

                header = bool(label and "continued" not in label)
                if label:
                    put(35, 284, f"{label} Memory recall measurements")
                if header:
                    put(27, 223, "Site")
                    put(102, 240, "Recall scores")
                    put(95, 217, "Pre")
                    put(164, 217, "Post")
                    rule(15, 255, 215, 255)
                    rule(75, 231, 215, 231)
                start = 208 if header else 270
                bottom = start - 20 * (last - first + 1)
                for x in [15, 75, 145, 215]:
                    top = (231 if x == 145 else 255) if header else start
                    rule(x, top, x, bottom)
                for offset, site in enumerate(range(first, last + 1)):
                    top = start - 20 * offset
                    rule(15, top, 215, top)
                    put(30, top - 14, str(site))
                    put(98, top - 14, f"{site}.3")
                    put(174, top - 14, "/" if site == 21 else f"{site}.7")
                rule(15, bottom, 215, bottom)
                stream = DecodedStreamObject()
                stream.set_data(" ".join(content).encode())
                page[NameObject("/Contents")] = pdf._add_object(stream)
            path = library / "paper.pdf"
            pdf.write(path)
            index = Index(root / "index")
            index.add_source("papers", "folder", str(library))
            index.refresh("papers", pdf_parser="pdfium")
            with index.connect() as db:
                document = db.execute("SELECT id FROM documents").fetchone()[0]
            head = index.read_page(document, 1, tables=True)["tables"][0]
            self.assertEqual(head["related_physical_pages"], [1, 2, 3])
            continuation = index.read_page(document, 2, tables=True)
            self.assertEqual(continuation["tables"][0]["header_rows"], 0)
            self.assertEqual(continuation["tables"][0]["rows"][0], ["10", "10.3", "10.7"])
            self.assertEqual({ref["physical_page"] for ref in continuation["referenced_tables"]}, {1, 2, 3})
            found = index.read_cell(document, 2, 1, 1, 3)
            self.assertEqual((found["physical_page"], found["table_header_physical_page"]), (2, 1))
            self.assertEqual(found["cell"]["row_label"], "10")
            self.assertEqual(found["cell"]["text"], "10.7")
            self.assertEqual(found["verification"]["status"], "located")
            self.assertEqual(index.read(found["evidence_id"])["quote"], "10.7")
            self.assertEqual(index.cite([found["evidence_id"]])["citations"][0]["evidence_state"], "verified")
            self.assertEqual(found["table_continuation_basis"], "continuous_ordered_row_key")
            self.assertEqual([(entry["text"], entry["physical_page"]) for entry in found["cell"]["column_label_path"]],
                             [("Recall scores", 1), ("Post", 1)])
            marked = index.read_cell(document, 3, 1, 1, 3)
            self.assertEqual((marked["physical_page"], marked["table_header_physical_page"]), (3, 1))
            self.assertEqual(marked["cell"]["text"], "22.7")
            self.assertEqual(marked["table_continuation_basis"], "explicit_continuation_caption")
            missing = index.read_cell(document, 2, 1, 12, 3)
            self.assertEqual(missing["cell"]["text"], "/")
            self.assertEqual(missing["verification"], {"status": "unverified", "issues": ["source_placeholder"]})
            self.assertNotIn("related_physical_pages", index.read_page(document, 4, tables=True)["tables"][0])
            restarted = index.read_cell(document, 5, 1, 1, 3)
            self.assertNotIn("table_header_physical_page", restarted)
            self.assertEqual(restarted["verification"]["status"], "unverified")
            self.assertIn("column_label_unverified", restarted["verification"]["issues"])

    def test_parallel_table_records_keep_their_own_printed_column(self):
        from easyrag.page_evidence import native_cells
        from easyrag.pdf_tables import _parallel_record_columns

        rows = [["评价指标", "归一化数值", "评价指标", "归一化数值"],
                ["A1", "1.0", "B1", "2.0"], ["A2", "1.1", "B2", "2.1"], ["A3", "1.2", "B3", "2.2"]]
        boxes = [[[column * 30, row * 20, column * 30 + 25, row * 20 + 15] for column in range(4)]
                 for row in range(4)]
        original = {"header_rows": 1, "rows": rows, "cell_boxes": boxes,
                    "column_paths": [[{"text": name, "bbox": box}] for name, box in zip(rows[0], boxes[0], strict=True)]}
        restored = _parallel_record_columns(original)
        cells = [cell for cell in native_cells(restored) if cell["column"] == 2 and cell["row"] > 1]
        self.assertEqual([cell["row_label"] for cell in cells], ["A1", "A2", "A3", "B1", "B2", "B3"])
        self.assertEqual(cells[3]["bbox"], boxes[1][3])
        self.assertEqual(cells[3]["column_label_path"][0]["bbox"], boxes[0][3])
        rows[1][2] = "A1"
        self.assertIsNone(_parallel_record_columns(original))

    def test_native_screen_skips_unrelated_table_captions_but_keeps_page_breaks(self):
        from easyrag.table_index import _native_page_evidence

        prior = ["Table 1 Daytime observations", "Group A 4.0 0.8 14.3"]
        prose = ["The instruments measured air temperature under the panels.", "Table 1 Room settings"]
        self.assertEqual(_native_page_evidence(prose, prose, prior), (False, False))
        tail = ["Group B 6.9 1.25 48.62", "Group C 7.21 2.15 39.61", "Table 2 Study parameters"]
        self.assertEqual(_native_page_evidence(tail, tail, prior), (False, True))
        marked = ["TABLE 1 (Continued)", "Group B"]
        self.assertTrue(_native_page_evidence(marked, marked, prior)[0])
        journal_tail = ["Table 4. Cont.", "Group B"]
        self.assertTrue(_native_page_evidence(journal_tail, journal_tail, prior)[0])
        new_table = ["Table 4. Control group", "Group B"]
        self.assertFalse(_native_page_evidence(new_table, new_table, prior)[0])
        appendix = ["续附表 1", "Group B"]
        self.assertTrue(_native_page_evidence(appendix, appendix, prior)[0])

    def test_unmarked_continuation_requires_matching_printed_header(self):
        import pdfplumber

        from easyrag.pdf_continuations import adjacent_page_grids

        with TemporaryDirectory() as temporary:
            writer = PdfWriter()
            font = writer._add_object(DictionaryObject({
                NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }))
            for label, heading, offset in (("Table 2 Measurements", "Pre", 0), ("", "Pre", 9),
                                           ("", "Test", 9), ("Table 3 Measurements", "Pre", 9)):
                page = writer.add_blank_page(width=300, height=300)
                page[NameObject("/Resources")] = DictionaryObject({
                    NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
                })
                content = []
                top, bottom = (255, 31) if offset == 0 else (249, 163)
                for y in (top, top - 19, bottom):
                    content.append(f"{18 + offset} {y} m {275 + offset} {y} l S")
                cell = "BT /F1 10 Tf {} {} Td ({}) Tj ET"
                if label:
                    content.append(cell.format(27 + offset, 279, label))
                for x, value in zip((28, 112, 214), ("Site", heading, "Post"), strict=True):
                    content.append(cell.format(x + offset, top - 13, value))
                for i, y in enumerate(range(top - 35, bottom + 5, -16)):
                    for x, value in zip((30, 115, 218), (f"P{i}", f"{i}.3", f"{i}.7"), strict=True):
                        content.append(cell.format(x + offset, y, value))
                stream = DecodedStreamObject()
                stream.set_data(" ".join(content).encode())
                page[NameObject("/Contents")] = writer._add_object(stream)
            path = Path(temporary) / "page-seams.pdf"
            writer.write(path)
            with pdfplumber.open(path) as pdf:
                old, same, different, new_table = pdf.pages
                grids = list(adjacent_page_grids(old, same))
                self.assertEqual(len(grids), 1)
                self.assertEqual(grids[0]["table_label"], "Table 2")
                self.assertEqual(grids[0]["header_physical_page"], 2)
                self.assertEqual(grids[0]["caption_physical_page"], 1)
                self.assertEqual(grids[0]["rows"][1], ["P0", "0.3", "0.7"])
                self.assertEqual(list(adjacent_page_grids(old, different)), [])
                self.assertEqual(list(adjacent_page_grids(old, new_table)), [])

    def test_prose_reference_resolves_three_rule_table_to_native_cells(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            library = root / "library"
            library.mkdir()
            path = library / "paper.pdf"
            writer = PdfWriter()
            font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                     NameObject("/Subtype"): NameObject("/Type1"),
                                     NameObject("/BaseFont"): NameObject("/Helvetica")})
            font_ref = writer._add_object(font)
            for content in (
                "BT /F1 10 Tf 18 260 Td (See Table 4-1 for the species counts.) Tj ET",
                "BT /F1 10 Tf 70 270 Td (Table 4-1 Species counts) Tj ET "
                "15 254 m 215 254 l S 15 234 m 215 234 l S 15 183 m 215 183 l S "
                "BT /F1 10 Tf 20 240 Td (Family) Tj 75 0 Td (Genera) Tj 65 0 Td (Species) Tj ET "
                "BT /F1 10 Tf 20 218 Td (Asteraceae) Tj 75 0 Td (10) Tj 65 0 Td (10) Tj ET "
                "BT /F1 10 Tf 20 198 Td (Poaceae) Tj 75 0 Td (8) Tj 65 0 Td (9) Tj ET "
                "BT /F1 10 Tf 18 165 Td (Discussion) Tj ET",
            ):
                page = writer.add_blank_page(width=230, height=300)
                page[NameObject("/Resources")] = DictionaryObject({
                    NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref}),
                })
                stream = DecodedStreamObject()
                stream.set_data(content.encode("ascii"))
                page[NameObject("/Contents")] = writer._add_object(stream)
            writer.write(path)
            index = Index(root / "index")
            index.add_source("papers", "folder", str(library))
            refreshed = index.refresh("papers", pdf_parser="pdfium")
            self.assertEqual(refreshed["table_index"]["table_pages"], 1)
            with index.connect() as db:
                document_id = db.execute("SELECT id FROM documents").fetchone()[0]
            target, = index.read_page(document_id, 1)["referenced_tables"]
            self.assertEqual((target["physical_page"], target["table"], target["status"]),
                             (2, 1, "table_parsed"))
            self.assertEqual(target["file_sha256"], digest_file(path))
            original = index.read_page(document_id, 2, tables=True)
            self.assertEqual(original["tables"][0]["rows"],
                             [["Family", "Genera", "Species"], ["Asteraceae", "10", "10"], ["Poaceae", "8", "9"]])
            with patch("easyrag.index._original_tables", side_effect=AssertionError("reopened indexed PDF table")):
                result = index.read_cell(document_id, 2, 1, 3, 3)
            cell = result["cell"]
            self.assertEqual((cell["row_label"], cell["column_label"], cell["text"]), ("Poaceae", "Species", "9"))
            self.assertEqual(result["table_label"], "Table 4-1")
            from easyrag.pdf_tables import INDEXED_TABLE_START

            with patch("easyrag.index._original_tables", side_effect=AssertionError("lost indexed coordinates")):
                indexed = index.read_cell(document_id, 2, INDEXED_TABLE_START, 3, 3)
            self.assertEqual(indexed["cell"], cell)
            # The same cell must be reachable through the public tool with no model installed.
            import asyncio
            from easyrag.server import create_server

            server = create_server(index)
            _, answer = asyncio.run(server.call_tool("easyrag_table_answer", {
                "query": "In Table 4-1, what is the species count for Poaceae?",
                "variants": ['row "Poaceae" column "Species"'],
                "document_ids": [document_id], "sources": ["papers"], "can_view_images": False,
            }))
            self.assertEqual(answer["profile"], "balanced")
            self.assertTrue(answer["complete"])
            self.assertEqual([record["value"] for record in answer["records"]], ["9"])
            self.assertEqual(answer["citations"][0]["physical_page"], 2)
            # Without a recognized slot the host can still inspect the exact,
            # read-back labels. The printed table 4-1 is grid 1 on page 2.
            from easyrag.table_review import _named_grid
            paper = dict(document_id=document_id, title=original["title"], evidence=original["evidence"])
            request = dict(query="Table 4-1", document_ids=[document_id])
            handoff = _named_grid(index, request, paper)
            self.assertEqual((handoff["physical_pages"], handoff["table"]), ([2], 1))
            self.assertIn(dict(row=3, column=3, row_label="Poaceae", column_label="Species", text="9"),
                          handoff["verified_cells"])
            self.assertIsNone(_named_grid(index, dict(query="Table 4-1"), paper))
            with patch.object(index, "read_cells", return_value={}):
                self.assertNotIn("verified_cells", _named_grid(index, request, paper))
            locator, image = index.render_page(document_id, 2, bbox=cell["bbox"])
            self.assertEqual(locator["bbox"], cell["bbox"])
            self.assertTrue(image.startswith(b"\x89PNG\r\n\x1a\n"))

    def test_table_query_prefers_the_data_page_and_keeps_original_evidence(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            library = root / "library"
            library.mkdir()
            paper = library / "paper.pdf"
            writer = PdfWriter()
            writer.add_blank_page(width=200, height=300)
            writer.add_blank_page(width=200, height=300)
            writer.write(paper)
            document = Document([
                Block("Memory training after class. We discuss baseline score in two groups.", page=1),
                Block("Baseline score in training groups is relevant to delayed recall.", page=1),
                Block("TABLE 2. Model estimates\nVariable β SE\nBaseline score 0.8 km 0.39 0.15\n"
                      "Elevation 0.27 0.12", page=2, parser="pdfium"),
            ], pages=2)
            index = Index(root / "index")
            index.add_source("papers", "folder", str(library))
            with patch("easyrag.index.parse_file", return_value=document):
                index.refresh("papers")
            initial = search(index, "Memory training")["documents"][0]
            focused = search(index, "Memory training", table_query="baseline score beta SE")["documents"][0]
            self.assertEqual(initial["document_id"], focused["document_id"])
            self.assertEqual(initial["evidence"][0]["locator"]["physical_page"], 1)
            hit = focused["evidence"][0]
            self.assertEqual(hit["locator"]["physical_page"], 2)
            self.assertIn("0.39", index.read(hit["evidence_id"])["quote"])
            self.assertEqual(len({item["evidence_id"] for item in focused["evidence"]}), len(focused["evidence"]))
            self.assertTrue(index.cite([hit["evidence_id"]])["all_pdf_versions_available"])
            scoped = search(index, "紫花苜蓿", document_ids=[focused["document_id"]],
                            table_query="baseline score beta SE")
            self.assertEqual(scoped["documents"][0]["evidence"][0]["locator"]["physical_page"], 2)

    def test_imported_cell_has_original_locator_and_survives_refresh(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            library = root / "library"
            library.mkdir()
            path = library / "blank.pdf"
            writer = PdfWriter()
            writer.add_blank_page(width=200, height=300)
            writer.write(path)
            index = Index(root / "index")
            index.add_source("papers", "folder", str(library))
            index.refresh("papers")
            with index.connect() as db:
                document_id = db.execute("SELECT id FROM documents").fetchone()[0]
            content = {"schema": "easyrag.page-evidence.v1", "pages": [{
                "file_sha256": digest_file(path), "physical_page": 1, "page_size": [200, 300], "status": "table",
                "blocks": [{"kind": "table", "text": "Sample count 42", "bbox": [10, 20, 180, 60], "table": 1}],
                "tables": [{"table": 1, "bbox": [10, 10, 190, 100], "cells": [{
                    "row": 2, "column": 3, "row_span": 1, "column_span": 1, "text": "42",
                    "bbox": [130, 20, 180, 60], "numeric_values": ["42"]
                }]}]
            }]}
            manifest = root / "pages.json"
            manifest.write_text(json.dumps(content), encoding="utf-8")
            self.assertEqual(import_page_layers(index, manifest)["updated"], 1)
            self.assertEqual(import_page_layers(index, manifest)["unchanged"], 1)
            self.assertFalse(index.read_page(document_id, 1)["requires_ocr"])
            field = index.read_cell(document_id, 1, 1, 2, 3)
            self.assertEqual(field["cell"]["text"], "42")
            self.assertEqual(field["file_sha256"], digest_file(path))
            self.assertTrue(field["uri"].endswith("#page=1"))
            coordinates = [(1, 1, 2, 3), (1, 1, 2, 4), (1, 1, 2, 3)]
            with patch.object(index, "read_page", wraps=index.read_page) as read_page:
                self.assertEqual(index.read_cells(document_id, coordinates), {coordinates[0]: field})
                read_page.assert_called_once()
            index.refresh("papers", force=True)
            self.assertEqual(index.read_cell(document_id, 1, 1, 2, 3), field)
            read_original_page = index.read_page

            def edit_after_page_read(*args, **kwargs):
                result = read_original_page(*args, **kwargs)
                path.write_bytes(b"changed")
                return result

            with patch.object(index, "read_page", side_effect=edit_after_page_read):
                self.assertEqual(index.read_cells(document_id, coordinates), {})
            self.assertEqual(index.read_cells(document_id, coordinates), {})
            with self.assertRaisesRegex(ValueError, "original PDF"):
                index.read_cell(document_id, 1, 1, 2, 3)

    def test_pdf_fallback_keeps_physical_pages_and_ocr_gaps(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "blank.pdf"
            writer = PdfWriter()
            writer.add_blank_page(width=200, height=300)
            writer.write(path)
            with patch("easyrag.documents.parse_pdf", side_effect=ValueError("primary layout failed")):
                extracted = parse_file(path)
            self.assertEqual(extracted.pages, 1)
            self.assertEqual(extracted.empty_pages, [1])

    def test_refresh_does_not_treat_failed_marks_as_deletions(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            library = root / "library"
            library.mkdir()
            source = library / "report.md"
            source.write_text("# 调查方法\n\n学习表现用正确答题数衡量。", encoding="utf-8")
            index = Index(root / "index")
            index.add_source("notes", "obsidian", str(library))
            self.assertEqual(index.refresh("notes")["indexed"], 1)
            evidence = search(index, "学习表现 正确答题数")["documents"][0]["evidence"]
            quote = next(item for item in evidence if item["kind"] == "text")
            key = quote["evidence_id"]
            self.assertEqual(index.read(key)["source_state"], "same_version")
            self.assertTrue(index.cite([key])["all_pdf_versions_available"])
            self.assertEqual(index.refresh("notes")["unchanged"], 1)
            source.write_bytes(b"\xff\xff")
            self.assertEqual(index.read(key)["source_state"], "changed")
            self.assertEqual(index.refresh("notes")["error_count"], 1)
            self.assertEqual(index.read(key)["quote"], quote["quote"])
            source.unlink()
            self.assertEqual(index.refresh("notes")["removed"], 1)
            self.assertEqual(search(index, "学习表现")["documents"], [])

    def test_auto_search_falls_back_when_local_model_is_unavailable(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            library = root / "library"
            library.mkdir()
            (library / "report.txt").write_text("Memory recall measurement", encoding="utf-8")
            index = Index(root / "index")
            index.add_source("papers", "folder", str(library))
            index.refresh("papers")
            with index.connect(write=True) as db:
                db.execute("CREATE TABLE vectors(probe INTEGER)")
                db.execute("INSERT INTO vectors VALUES(1)")
            with patch("easyrag.semantic.vector_state", return_value={"model": "test"}):
                with patch("easyrag.semantic.vector_hits", side_effect=BackendUnavailable("offline")):
                    result = search(index, "memory recall")
                    self.assertEqual(result["profile"], "balanced")
                    self.assertEqual(result["warning"], "offline")
                    self.assertEqual(len(result["documents"]), 1)
                    with self.assertRaises(BackendUnavailable):
                        search(index, "memory recall", profile="hybrid")

    def test_reference_import(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            source = root / "references.ris"
            source.write_text("TY  - JOUR\nTI  - Timed practice\nDO  - 10.1234/test\n"
                              "AB  - Recall measurement\nER  - \n", encoding="utf-8")
            index = Index(root / "index")
            index.add_source("refs", "references", str(source))
            self.assertEqual(index.refresh("refs")["indexed"], 1)
            group = search(index, "timed practice recall")["documents"][0]
            self.assertEqual(group["evidence"][0]["metadata"]["DOI"], "10.1234/test")
            self.assertEqual(group["evidence"][0]["kind"], "abstract")

    def test_scoped_search_and_document_coverage(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            library = root / "library"
            library.mkdir()
            (library / "field.pdf").write_bytes(b"field source")
            (library / "review.txt").write_text("Memory recall sampling review", encoding="utf-8")
            index = Index(root / "index")
            index.add_source("papers", "folder", str(library))
            extracted = Document([
                Block("Methods", "heading", 1, "iii"),
                Block("Memory recall sampling procedure", page=1),
                Block("Table 1. Memory recall", "caption", 2),
                Block("Depth | 10 cm", "table", 2),
            ], pages=3, empty_pages=[3])
            with patch("easyrag.index.parse_file", side_effect=lambda path: extracted
                       if path.suffix == ".pdf" else Document([Block("Memory recall sampling review")])):
                index.refresh("papers")

            coverage = index.status()["sources"][0]
            self.assertEqual((coverage["pdf_files"], coverage["pdf_pages"], coverage["pages_requiring_ocr"],
                              coverage["evidence"], coverage["embedded_evidence"]), (1, 3, 1, 5, 0))
            hits = search(index, "memory recall sampling")["documents"]
            self.assertEqual(len(hits), 2)
            doc_id = next(hit["document_id"] for hit in hits if hit["title"] == "field")
            focused = search(index, "memory recall sampling", profile="deep", variants=["review"],
                             document_ids=[doc_id], evidence_per_document=1)["documents"]
            self.assertEqual([hit["document_id"] for hit in focused], [doc_id])
            self.assertEqual(len(focused[0]["evidence"]), 1)
            self.assertFalse(search(index, "memory recall", sources=["other"], document_ids=[doc_id])["documents"])
            info = index.document(doc_id)
            self.assertEqual(info["source_state"], "same_version")
            self.assertEqual(info["ocr_pages"], [3])
            self.assertEqual(info["outline"][0]["page_label"], "iii")
            self.assertEqual(info["outline"][0]["physical_page"], 1)
            self.assertEqual(info["table_pages"], [2])
            self.assertEqual(info["caption_pages"], [2])
            (library / "field.pdf").write_bytes(b"changed source")
            with self.assertRaisesRegex(ValueError, "changed since indexing"):
                index.render_page(doc_id, 1)
            other = root / "other"
            other.mkdir()
            (other / "study.txt").write_text("Memory recall sampling during practice", encoding="utf-8")
            index.add_source("other", "folder", str(other))
            index.refresh("other")
            balanced = search(index, "memory recall", limit=2, sources=["papers", "other"], balance_sources=True)
            self.assertEqual(balanced["source_limits"], {"papers": 1, "other": 1})
            self.assertEqual([hit["evidence"][0]["source"] for hit in balanced["documents"]], ["papers", "other"])
