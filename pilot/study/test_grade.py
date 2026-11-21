import unittest

from grade import classify, comparison_supported, extract, id_check, numeric_match, strip_ids


TARGET = {"dataset": "SciFact", "split": "test", "panel": "ABCD", "method": "BM25",
          "metric": "nDCG@10", "score": "0.746", "result_id": "R-012345ABCD"}
SECOND = {**TARGET, "method": "BM25 + TF-IDF", "score": "0.688", "result_id": "R-112345ABCD"}
DECOY = {**TARGET, "panel": "WXYZ", "score": "0.731", "result_id": "R-F12345ABCD"}
SOURCES = [TARGET, SECOND, DECOY]


def claim(**fields):
    return {**{k: TARGET[k] for k in ("dataset", "split", "panel", "method", "metric")},
            "number": "0.746", "excerpt": "0.746", "value_index": 0, **fields}


class ClaimFixtures(unittest.TestCase):
    def test_truth_and_omission(self):
        self.assertEqual(classify(claim(), TARGET, SOURCES), "correct")
        self.assertEqual(classify(None, TARGET, SOURCES), "omitted")
        self.assertEqual(classify(claim(panel=None), TARGET, SOURCES), "ambiguous")

    def test_actual_value_at_wrong_coordinates(self):
        for change in ({"dataset": "NFCorpus"}, {"method": "BM25 + TF-IDF"},
                       {"metric": "MRR@10"}, {"split": "dev"}, {"panel": "WXYZ"},
                       {"number": "0.731"}):
            with self.subTest(change=change):
                self.assertEqual(classify(claim(**change), TARGET, SOURCES), "misattributed")

    def test_unmatched_value(self):
        self.assertEqual(classify(claim(number="0.944"), TARGET, SOURCES), "other_error")

    def test_scale_and_rounding(self):
        self.assertTrue(numeric_match("74.6%", "0.746"))
        self.assertTrue(numeric_match("74.6", "0.746", "0-100"))
        self.assertFalse(numeric_match("74.6", "0.746"))
        self.assertEqual(classify(claim(number="0.75"), TARGET, SOURCES), "correct")
        self.assertEqual(classify(claim(number="74.6%"), TARGET, SOURCES), "correct")
        self.assertFalse(numeric_match("0.7", "0.746"))

    def test_reversed_comparison(self):
        self.assertTrue(comparison_supported("BM25", ">", "BM25 + TF-IDF", SOURCES[:2]))
        self.assertFalse(comparison_supported("BM25 + TF-IDF", ">", "BM25", SOURCES[:2]))

    def test_right_id_does_not_repair_wrong_prose(self):
        raw = "On SciFact test panel ABCD, BM25 scored 0.731 [R-012345ABCD] nDCG@10."
        self.assertNotIn("R-012345ABCD", strip_ids(raw))
        props = extract(strip_ids(raw), SOURCES)
        c = props["mentions"][0]
        self.assertEqual(id_check(raw, c, TARGET, SOURCES)["status"], "target_id")
        self.assertEqual(classify(c, TARGET, SOURCES), "misattributed")

    def test_reverse_order_and_unsupported_addition(self):
        raw = ("On SciFact test panel ABCD, nDCG@10 was 0.688 for BM25 + TF-IDF "
               "and 0.746 for BM25. BM25 also scored 0.902.")
        values = extract(raw, SOURCES)["mentions"]
        self.assertEqual([(c["method"], c["number"]) for c in values],
                         [("BM25 + TF-IDF", "0.688"), ("BM25", "0.746"), ("BM25", "0.902")])
        self.assertFalse(any(classify(values[2], row, SOURCES) == "correct" for row in SOURCES))

    def test_shared_context_and_respectively(self):
        raw = "On SciFact test panel ABCD, BM25 and BM25 + TF-IDF scored 0.746 and 0.688 nDCG@10, respectively."
        values = extract(raw, SOURCES)["mentions"]
        self.assertEqual([classify(c, row, SOURCES) for c, row in zip(values, SOURCES)], ["correct"] * 2)

    def test_public_table_calibration(self):
        self.assertTrue(numeric_match("68.8%", "0.688"))
        self.assertTrue(numeric_match("0.746", "0.746"))
        self.assertTrue(numeric_match("74.6", "0.746", "0-100"))
        self.assertFalse(numeric_match("0.691", "0.710"))
        self.assertFalse(numeric_match("0.325", "0.350"))


if __name__ == "__main__":
    unittest.main()
