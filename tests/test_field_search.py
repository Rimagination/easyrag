from unittest import TestCase
from unittest.mock import Mock, patch

from easyrag.field_search import find_field


def paper(document, rows):
    return {"document_id": document, "title": document, "evidence": [{"evidence_id": f"{document}-{page}", "title": document,
            "locator": {"physical_page": page, "path": f"{document}.pdf"}, "kind": "text", "quote": quote}
            for page, quote in rows]}


class FieldSearchTest(TestCase):
    def test_missing_doi_cannot_expand_the_original_scope(self):
        request = {"query": "10.1234/target field", "sources": ["collection"], "document_ids": ["chosen"],
                   "limit": 8, "table_query": None}
        index = Mock()
        with patch("easyrag.field_search.search", return_value={"documents": [paper("chosen", [(1, "field")])]}) as lookup:
            result = find_field(index, request, "sensor depth")
        self.assertEqual(result, {"status": "requested_paper_not_found", "pages": []})
        self.assertEqual(lookup.call_count, 1)
        self.assertEqual(lookup.call_args.kwargs["sources"], ["collection"])
        self.assertEqual(lookup.call_args.kwargs["document_ids"], ["chosen"])
        index.read_page.assert_not_called()

    def test_threshold_caption_prefers_adjacent_original_text_and_skips_read_pages(self):
        request = {"query": "rain threshold", "sources": ["collection"], "document_ids": [],
                   "limit": 8, "table_query": None}
        docs = [paper("primary", [(3, "Rain threshold: below 10 mm"),
                                  (5, "Fig. 2 Rain threshold: below 10 mm"),
                                  (4, "Rain threshold response in the dry plot was 10 mm.")]),
                paper("secondary", [(2, "Rain threshold: below 7 mm")])]
        index = Mock()
        index.read_page.side_effect = lambda doc, pg, **kwargs: {"source_state": "same_version", "physical_page": pg}
        with patch("easyrag.field_search.search", return_value={"documents": docs}):
            result = find_field(index, request, "rain threshold", [("primary", 3)])
        self.assertEqual([item["matched_evidence_id"] for item in result["pages"]], ["primary-5", "primary-4"])
