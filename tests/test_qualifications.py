from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from easyrag import support
from easyrag.qualifications import gaps
from easyrag.review import _distinct_targets


class QualificationTests(TestCase):
    def codes(self, text, *quotes):
        paper = SimpleNamespace(chunks=[])
        return [item["code"] for item in gaps(text, quotes, paper)]

    def test_neighboring_statistical_test_beats_another_outcome(self):
        means = "Wing length averaged 12 ± 1 and 13 ± 2 mm respectively."
        test = "Wing length differed by region (P = .003)."
        paper = SimpleNamespace(chunks=[(2, "Wing length was unrelated to mass (P = .90).")],
                                pages={6: "Water was 18°C.\n2.3 | Results\n" + test + " " + means})
        problem, = gaps("两区的翅长相近", [means], paper)
        self.assertEqual(problem["candidates"][0], {"page": 6, "quote": test})
        self.assertEqual(self.codes("翅长显著增加", means), ["test"])
        self.assertFalse(self.codes("两区翅长差异显著", means, test))

    def test_equivalence_and_null(self):
        original = "We did not detect a difference between the two groups."
        self.assertIn("comparison", self.codes("两组完全相同", original))
        self.assertFalse(self.codes("未检出显著差异", original))
        self.assertFalse(self.codes("未检出差异并不意味着完全相同", original))
        self.assertTrue(support.issues("未检出差异", "The response was significant.", "association"))
        self.assertFalse(support.issues("未达显著", "Rates were marginally significantly lower.", "association"))

    def test_discrete_and_continuous(self):
        sampling = "Leaf mass was measured at 0, 5, 15, and 45 minutes."
        self.assertIn("schedule", self.codes("连续测量叶片质量", sampling))
        self.assertFalse(self.codes("分时测量叶片质量", sampling))
        self.assertFalse(self.codes("连续测量叶片质量", sampling, "Leaf mass was continuously measured."))
        self.assertIn("schedule", self.codes("持续记录", "在0、10、30分钟测定体重。"))

    def test_definition_and_population(self):
        self.assertIn("male_sample", self.codes("在所统计雄鸟中的比例", "Only females were counted."))
        self.assertFalse(self.codes("在所统计雄鸟中的比例", "Only males were counted."))
        self.assertIn("analysis_set", self.codes("在完成随访的样本中", "200 participants were enrolled."))
        self.assertFalse(self.codes("在完成随访的样本中", "160 participants completed follow-up."))
        self.assertIn("time_share", self.codes("休息时间占比下降", "The resting ratio declined."))
        self.assertFalse(self.codes("休息时间占比下降", "Rest was expressed as a fraction of recording time."))

    def test_measure_type_and_scale(self):
        self.assertIn("distance", self.codes("最小迁移距离", "Maximum migration distance increased."))
        self.assertFalse(self.codes("最小迁移距离", "Minimum migration distance increased."))
        self.assertIn("mean", self.codes("平均值为两天", "The median was two days."))
        self.assertIn("median", self.codes("中位数为两天", "The mean was two days."))
        self.assertIn("duration", self.codes("短时暴露后", "The response changed after exposure."))
        self.assertFalse(self.codes("短时暴露后", "Following a brief exposure, respiration increased."))

    def test_page_furniture_and_scientific_units(self):
        desired = "Loss was observed at 38°C."
        page = "4 of 12 | AUTHOR et al.\n2.1 | Protocol\n2.1.2 | Thermal limits\n" + desired + "\nFIGURE 4 Another result."
        self.assertEqual(support.sentence(page, "Loss was observed"), desired)
        sentence = "Length and height increased (Figs. 3, 5)."
        self.assertEqual(support.sentence("Results\n"+sentence, "height increased"), sentence)
        prefix = "Water first inundated the nest,"
        self.assertEqual(support._leading_clause("A sentence. "+prefix+"\nTABLE 4 Rates."), prefix)
        self.assertFalse(support._leading_clause("The other analysis ended here."))
        self.assertFalse(support.sentence("Lee et al. | 5 of 9\nresulting in a longer delay.", "longer delay"))

    def test_wrapped_heading_before_result(self):
        sentence = "Dispersal distances were measured on foot."
        page = "Previous result.\r\n3.1 | Effects of climate on\r\nmovement\r\n" + sentence
        self.assertEqual(support.sentence(page, "measured on foot"), sentence)

    def test_long_caption_keeps_units_and_terminal_qualifier(self):
        label = "在受控处理组中比较体温。" * 9 + "3.2 ± 0.5 °C（均值 ± 标准差）"
        hit = dict(physical_page=1, uri="file:///a.pdf#page=1", quote="Results.")
        self.assertEqual(support._prose({"proof":{}, "value":"Results."}, hit, label)["field"], label)

    def test_dedup_preserves_cell_identity(self):
        one = dict(proof=dict(uri="same", quote="50", bbox=[0,1,2,3]), value="50")
        other = dict(proof={**one["proof"],"bbox":[0,5,2,7]}, value="50")
        targets, slots = _distinct_targets([one, one, other])
        self.assertEqual(slots, [0,0,1])
        self.assertEqual(targets, [one, other])

    def test_numeric_chat_cannot_skip_a_method_check(self):
        row = dict(status="已定位", field="max", value="12", proof=dict(document_id=1, file_sha256="h",
                   quote="Distance was 12 km.", physical_page=4, measurement={"excerpt":"12 km"}))
        with patch.object(support,"_paper", return_value=SimpleNamespace(chunks=[])), \
             patch.object(support,"measure",return_value=[{"quote":"Distance was 12 km.", "physical_page":4}]):
            self.assertEqual(support.answer_witnesses(None,"最大距离为12千米[[1]]", [row]), [None])
        self.assertEqual(row["status"], "待核")

