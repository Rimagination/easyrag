import unittest

from easyrag.page_rank import PageRank, prefer_language, table_matches


class PageRankTests(unittest.TestCase):
    def test_numbered_caption_beats_repeated_prose_and_different_table(self):
        pages = {1: "Table 2 shows contrast between plots. A B 032 04 5.\n" * 5,
                 2: "Table 3. Plot carbon\nIndex A B\nCarbon 1.3 2.1\n" * 3,
                 4: "表２　水分与温度\nSite A B\nCarbon 10 20\nWater 15 43"}
        rank = PageRank("原表 2 中 Carbon 在 A 和 B 两组分别是多少", [], "table", pages, 2)
        self.assertEqual(rank.choose(pages), 4)
        self.assertEqual(rank.verify(pages, 2)[0], 4)

    def test_matching_grid_preserves_error_terms_and_rejects_repeated_headers(self):
        rows = [["Index", "Dry", "Wet"], ["Density", "0.2±0.01", "0.4±0.03"]]
        grid = {"table_key": "1", "table_label": "Table 1", "rows": rows,
                "column_paths": [[], [{"text": "Dry"}], [{"text": "Wet"}]],
                "row_paths": [[], [{"text": "Density"}]]}
        text = "Table 1. Field observations\nIndex Dry Wet\nDensity 0.2±0.01 0.4±0.03"
        query = "原表 1 的 Density 在 Dry 和 Wet 的值"
        hint = table_matches(text, query, [], [grid])[0]
        self.assertEqual(hint["candidate_cells"], [
            {"row": 2, "column": 2, "text": "0.2±0.01"},
            {"row": 2, "column": 3, "text": "0.4±0.03"},
        ])
        changed = text.replace("0.4", "0.5")
        self.assertNotIn("candidate_cells", table_matches(changed, query, [], [grid])[0])
        grid["column_paths"][2] = [{"text": "Dry"}]
        self.assertNotIn("candidate_cells", table_matches(text, query, [], [grid])[0])
        self.assertFalse(table_matches(text, "表 3 Density", [], [grid]))

    def test_text_only_table_keeps_target_row_and_column_hints(self):
        text = "表１ 对照试验\n指标 干旱 湿润\n产量 12.3 8.4\n生物量 4 8\n表２ 补充\n产量 30 40"
        hints = table_matches(text, "查表 1 干旱和湿润的产量", [], None)
        self.assertEqual(hints[0]["header_candidates"], ["指标 干旱 湿润"])
        self.assertEqual(hints[0]["row_candidates"], ["产量 12.3 8.4"])

    def test_neighbor_override_and_blank_pages(self):
        texts = {1: "Discussion\nFoliage response.", 2: "Foliage response\nGrowth",
                 3: "Results\nFoliage growth was 22% and 37% at a threshold of 0.6."}
        rank = PageRank("Results 中 foliage growth 超过 0.6 时两组各是多少百分比", [], "best", texts, 1)
        self.assertEqual(rank.verify(texts, 1)[0], 3)
        self.assertEqual(rank.verify({1: " ", 2: ""}, 1), (1, None))

    def test_section_opening_beats_repetition_on_later_page(self):
        texts = {3: "Results\nCoverage was 35%.", 4: "Coverage was 20%, 50%, 31%, 78%."}
        rank = PageRank("Results 开头的 coverage 百分比", [], "best", texts, 4)
        self.assertEqual(rank.choose(texts), 3)

    def test_mixed_methods_page_retains_measurements_before_results(self):
        pages = {2: "荒漠草地植物调查\n1 材料与方法\n1.1 研究区概况\n荒漠草地植物调查",
                 3: "1.2 样地设置\n每个样地布设4条样线，每条有8个样方。\n2 结果与分析\n冠层覆盖度",
                 4: "草地植物调查结果显示样线之间有差异。"}
        rank = PageRank("荒漠草地植物调查的方法，每个样地几条样线，几个样方？", [], "methods", pages, 2)
        self.assertEqual(rank.choose(pages), 3)
        self.assertEqual(rank.verify({3: pages[3], 4: pages[4]}, 3)[0], 3)
        self.assertEqual(rank.score(3, pages[3]), rank.score(3, pages[3] + "\n样地设置 28条样线 6个样方"))

    def test_method_continuation_stops_at_break_and_can_restart(self):
        pages = {2: "2. Materials & Methods\nSite conditions", 3: "Temperature records",
                 4: "We measured light every 10 days.\n3. Results\nSamples",
                 5: "Light every 40 days", 6: "Methods\nExposure", 8: "Mean light"}
        rank = PageRank("Methods 中 measured light 的间隔多少天", [], "methods", pages, 2)
        self.assertEqual(rank.continued, {3, 4})
        self.assertEqual(rank.verify({4: pages[4], 5: pages[5]}, 5)[0], 4)
        self.assertEqual(rank.score(4, "Results\nWe measured light every 10 days."), 0)

    def test_original_page_boundaries_override_index_during_verification(self):
        pages = {1: "Abstract", 2: "Field sites", 3: "Results\nObservation"}
        rank = PageRank("Methods 中 shade plots 接收多少百分比", [], "methods", pages, 2)
        raw = {2: "Materials and Methods\nField sites", 3: "Shade plots received 20% and 50%.\nResults\nYield"}
        self.assertEqual(rank.verify(raw, 2)[0], 3)
        self.assertEqual(rank.continued, set())

    def test_numbered_references_without_heading_do_not_seed_method_search(self):
        from easyrag.research import _section_hint
        query = "草地含水量观测的研究方法，传感器埋深是多少"
        refs = "\n".join(f"[{i}] 李某. 草地含水量观测的研究方法[J]. 学报, 2019, 20(3)" for i in range(34, 42))
        pages = {2: "材料与方法\n野外采样", 3: "传感器埋深为20厘米。\n2 结果", 8: "参考文献", 9: refs}
        seed = _section_hint({n: [t] for n, t in pages.items()}, 9, "methods", query, [])
        self.assertNotEqual(seed, 9)
        rank = PageRank(query, [], "methods", pages, 9, {9: 1})
        self.assertEqual(rank.choose(pages), 3)
        self.assertEqual(rank.verify({3: pages[3], 9: refs}, 9)[0], 3)
        self.assertGreater(rank.score(9, "传感器埋深按文献[1][2][3][4]设置。"), 0)
        self.assertGreater(rank.score(9, "Methods\n传感器埋深为20厘米。\nReferences\n" + refs), 0)

    def test_ranked_passage_breaks_a_close_narrative_tie_but_not_an_exact_caption(self):
        pages = {3: "Biomass in paired stands 15 20", 4: "Biomass in paired stands 24 27"}
        query = "正文比较 paired stands 的 biomass"
        self.assertEqual(PageRank(query, [], "best", pages, 3, {4: 1, 3: 16}).choose(pages), 4)
        tables = {n: f"Table {n} Biomass\n{t}" for n, t in pages.items()}
        self.assertEqual(PageRank("表 3 Biomass", [], "table", tables, 4, {4: 1}).choose(tables), 3)

    def test_end_matter_and_abstract_do_not_displace_method_or_results(self):
        pages = {2: "Abstract\nResults\nAcidity increased by 11% and 16%.",
                 5: "Sampling\nAcidity increased by 24% and 32%.",
                 9: "Author contributions\nA: sampling B: sampling and analysis"}
        self.assertEqual(PageRank("结果正文 acidity 增加百分比", [], "best", pages, 2).choose(pages), 5)
        self.assertEqual(PageRank("方法中 Sampling 测定 acidity", [], "methods", pages, 9).choose(pages), 5)

    def test_explicit_language_uses_dense_evidence_only_with_corroboration(self):
        docs = [{"title": "Carbon pools", "evidence": [], "_page_ranks": {4: 30}},
                {"title": "Soil carbon", "evidence": [], "_page_ranks": {2: 1}}]
        result = {"documents": docs, "expansion_terms": ["soil", "carbon"]}
        prefer_language(result, "英文论文中的土壤有机碳")
        self.assertEqual(docs[0]["title"], "Soil carbon")

    def test_explicit_language_requires_corroboration(self):
        docs = [{"title": "草地研究", "evidence": []},
                {"title": "Forest carbon", "evidence": [{"quote": "carbon allocation"}]}]
        result = {"documents": docs}
        prefer_language(result, "英文论文")
        self.assertEqual(docs[0]["title"], "草地研究")
        result["expansion_terms"] = ["forest", "carbon"]
        prefer_language(result, "10.1234/abc 的英文论文")
        self.assertEqual(docs[0]["title"], "草地研究")
        prefer_language(result, "森林固碳的英文研究")
        self.assertEqual(docs[0]["title"], "Forest carbon")
