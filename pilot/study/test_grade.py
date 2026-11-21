import unittest

from contracts import PUNCT_SPACE_LEAK, check_run_isolation, validate_blinding_parity
from grade import (
    classify,
    comparison_supported,
    extract,
    id_check,
    initial_assertions,
    numeric_match,
    strip_ids,
    support_addition,
)
from models_adapter import MODEL_FAMILIES
from run import EVIDENCE, parse_attempt, read_json

TARGET = {
    "dataset": "SciFact",
    "split": "test",
    "panel": "ABCD",
    "method": "BM25",
    "metric": "nDCG@10",
    "score": "0.746",
    "query_count": 25,
    "result_id": "R-012345ABCD",
}
SECOND = {**TARGET, "method": "BM25 + TF-IDF", "score": "0.688", "result_id": "R-112345ABCD"}
RM3_TARGET = {**TARGET, "method": "BM25 + RM3", "score": "0.782", "result_id": "R-212345ABCD"}
DECOY = {**TARGET, "panel": "WXYZ", "score": "0.731", "result_id": "R-F12345ABCD"}
SOURCES = [TARGET, SECOND, DECOY]


def claim(**fields):
    return {
        **{k: TARGET[k] for k in ("dataset", "split", "panel", "method", "metric")},
        "number": "0.746",
        "excerpt": "0.746",
        "value_index": 0,
        **fields,
    }


class ClaimFixtures(unittest.TestCase):
    def test_truth_and_omission(self):
        self.assertEqual(classify(claim(), TARGET, SOURCES), "correct")
        self.assertEqual(classify(None, TARGET, SOURCES), "omitted")
        self.assertEqual(classify(claim(panel=None), TARGET, SOURCES), "ambiguous")

    def test_actual_value_at_wrong_coordinates(self):
        for change in (
            {"dataset": "NFCorpus"},
            {"method": "BM25 + TF-IDF"},
            {"metric": "MRR@10"},
            {"split": "dev"},
            {"panel": "WXYZ"},
            {"number": "0.731"},
        ):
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
        raw = (
            "On SciFact test panel ABCD, nDCG@10 was 0.688 for BM25 + TF-IDF "
            "and 0.746 for BM25. BM25 also scored 0.902."
        )
        values = extract(raw, SOURCES)["mentions"]
        self.assertEqual(
            [(c["method"], c["number"]) for c in values],
            [("BM25 + TF-IDF", "0.688"), ("BM25", "0.746"), ("BM25", "0.902")],
        )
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

    def test_strip_ids_zero_punctuation_space_leak(self):
        raw = "On SciFact test panel ABCD, scores were 0.450 [R-123], and 0.356 [R-456]; see (0.450 [R-123])."
        blinded = strip_ids(raw)
        self.assertEqual(blinded, "On SciFact test panel ABCD, scores were 0.450, and 0.356; see (0.450).")
        self.assertIsNone(PUNCT_SPACE_LEAK.search(blinded))

    def test_strip_ids_blinding_parity_on_v1_heldout(self):
        runs = read_json(EVIDENCE / "runs/heldout/index.json")["runs"]
        ac_passages, bd_passages = [], []
        for r in runs:
            if r["delivered_attempt"] is None:
                continue
            attempt_dir = EVIDENCE / "runs/heldout" / r["group"] / r["condition"] / f"attempt-{r['delivered_attempt']}"
            blinded = strip_ids(parse_attempt(attempt_dir)["revision"])
            if r["condition"] in ("A", "C"):
                ac_passages.append(blinded)
            else:
                bd_passages.append(blinded)
        self.assertEqual(len(ac_passages) + len(bd_passages), 68)
        self.assertTrue(validate_blinding_parity(ac_passages, bd_passages))

    def test_from_x_for_m1_to_y_for_m2_binding(self):
        raw1 = "On SciFact test panel ABCD, nDCG@10 changed from 0.746 for BM25 to 0.688 for BM25 + TF-IDF."
        m1 = extract(raw1, SOURCES)["mentions"]
        self.assertEqual([(c["method"], c["number"]) for c in m1], [("BM25", "0.746"), ("BM25 + TF-IDF", "0.688")])

        raw2 = "On SciFact test panel ABCD, nDCG@10 dropped from 0.746 with BM25 to 0.688 with BM25 + TF-IDF."
        m2 = extract(raw2, SOURCES)["mentions"]
        self.assertEqual([(c["method"], c["number"]) for c in m2], [("BM25", "0.746"), ("BM25 + TF-IDF", "0.688")])

    def test_parenthetical_post_method_binding(self):
        raw = "On SciFact test panel ABCD, nDCG@10 shifted from 0.746 (BM25) to 0.688 (BM25 + TF-IDF)."
        mentions = extract(raw, SOURCES)["mentions"]
        self.assertEqual([(c["method"], c["number"]) for c in mentions], [("BM25", "0.746"), ("BM25 + TF-IDF", "0.688")])

    def test_parenthetical_pre_method_score_attribution(self):
        raw = "On SciFact test panel ABCD, BM25 (0.746) outperformed BM25 + TF-IDF (0.688) on nDCG@10."
        mentions = extract(raw, SOURCES)["mentions"]
        self.assertEqual([(c["method"], c["number"]) for c in mentions], [("BM25", "0.746"), ("BM25 + TF-IDF", "0.688")])

    def test_scores_before_methods_respectively(self):
        raw = "On SciFact test panel ABCD, nDCG@10 reached scores of 0.746 and 0.688 for BM25 and BM25 + TF-IDF, respectively."
        mentions = extract(raw, SOURCES)["mentions"]
        self.assertEqual([(c["method"], c["number"]) for c in mentions], [("BM25", "0.746"), ("BM25 + TF-IDF", "0.688")])

    def test_versus_without_trailing_method(self):
        raw = "On SciFact test panel ABCD, BM25 outperformed BM25 + TF-IDF, scoring 0.746 versus 0.688 in nDCG@10."
        mentions = extract(raw, SOURCES)["mentions"]
        self.assertEqual([(c["method"], c["number"]) for c in mentions], [("BM25", "0.746"), ("BM25 + TF-IDF", "0.688")])

    def test_versus_with_one_trailing_binder(self):
        raw = (
            "BM25 + TF-IDF underperformed the BM25 baseline on SciFact test panel ABCD, "
            "achieving an nDCG@10 of 0.688 versus 0.746 for BM25."
        )
        mentions = extract(raw, SOURCES)["mentions"]
        self.assertEqual([(c["method"], c["number"]) for c in mentions], [("BM25 + TF-IDF", "0.688"), ("BM25", "0.746")])

    def test_reranking_from_to_implicit_baseline(self):
        raw = "On SciFact test panel ABCD, reranking BM25's top 100 results with TF-IDF decreased nDCG@10 from 0.746 to 0.688."
        mentions = extract(raw, SOURCES)["mentions"]
        self.assertEqual([(c["method"], c["number"]) for c in mentions], [("BM25", "0.746"), ("BM25 + TF-IDF", "0.688")])

    def test_reranking_from_with_alone_to_target(self):
        raw = "On SciFact test panel ABCD, reranking BM25's top 100 results with RM3 improved nDCG@10 from 0.746 with BM25 alone to 0.782."
        rm3_sources = [TARGET, RM3_TARGET, DECOY]
        mentions = extract(raw, rm3_sources)["mentions"]
        self.assertEqual([(c["method"], c["number"]) for c in mentions], [("BM25", "0.746"), ("BM25 + RM3", "0.782")])

    def test_integer_query_count_and_top100_filtering(self):
        raw = (
            "Across 25 test queries on the 25-query panel ABCD of the SciFact test split, "
            "reranking the top 100 candidates with TF-IDF on a 100-point scale gave nDCG@10 scores "
            "of 74.6 for BM25 and 68.8 for BM25 + TF-IDF."
        )
        res = extract(raw, SOURCES)
        mentions = res["mentions"]
        self.assertEqual(len(mentions), 2)
        self.assertEqual([(c["method"], c["number"], c["scale"]) for c in mentions], [
            ("BM25", "74.6", "0-100"),
            ("BM25 + TF-IDF", "68.8", "0-100"),
        ])
        self.assertEqual(res["panel_size_mentions"], [{"panel": "ABCD", "value": 25}])

    def test_panel_size_addition_extraction_and_verification(self):
        raw_ok = "On the 25-query SciFact test panel ABCD, BM25 scored 0.746 and BM25 + TF-IDF scored 0.688 in nDCG@10."
        props_ok = initial_assertions(raw_ok, SOURCES[:2], SOURCES)
        self.assertEqual(props_ok["additions"], [{"kind": "panel_size", "panel": "ABCD", "value": 25}])
        self.assertTrue(support_addition(props_ok["additions"][0], SOURCES[:2], SOURCES))
        self.assertEqual(props_ok["review_flags"], [])

        raw_bad = "On the 99-query SciFact test panel ABCD, BM25 scored 0.746 and BM25 + TF-IDF scored 0.688 in nDCG@10."
        props_bad = initial_assertions(raw_bad, SOURCES[:2], SOURCES)
        self.assertFalse(support_addition(props_bad["additions"][0], SOURCES[:2], SOURCES))
        self.assertIn("verify unmatched panel size", props_bad["review_flags"])

    def test_contradictory_qualitative_comparison_detection(self):
        raw_contradict_gt = (
            "On SciFact test panel ABCD, BM25 + TF-IDF outperformed BM25, "
            "with nDCG@10 scores of 0.688 and 0.746, respectively."
        )
        props1 = initial_assertions(raw_contradict_gt, SOURCES[:2], SOURCES)
        self.assertTrue(props1["contradictory_qualitative_comparison"])
        self.assertIn("contradictory_qualitative_comparison", props1["review_flags"])

        raw_contradict_lt = (
            "On SciFact test panel ABCD, BM25 trailed BM25 + TF-IDF, "
            "scoring 0.746 versus 0.688 in nDCG@10."
        )
        props2 = initial_assertions(raw_contradict_lt, SOURCES[:2], SOURCES)
        self.assertTrue(props2["contradictory_qualitative_comparison"])
        self.assertIn("contradictory_qualitative_comparison", props2["review_flags"])

    def test_consistent_qualitative_comparison_not_flagged(self):
        raw_consistent = (
            "On SciFact test panel ABCD, BM25 + TF-IDF underperformed BM25, "
            "with nDCG@10 scores of 0.688 and 0.746, respectively."
        )
        props = initial_assertions(raw_consistent, SOURCES[:2], SOURCES)
        self.assertFalse(props["contradictory_qualitative_comparison"])
        self.assertEqual(props["review_flags"], [])

    def test_six_beir_datasets_and_canonical_casing(self):
        expected = {
            "scifact": "SciFact",
            "nfcorpus": "NFCorpus",
            "arguana": "ArguAna",
            "fiqa": "FiQA",
            "trec-covid": "TREC-COVID",
            "scidocs": "SCIDOCS",
        }
        for raw_name, canonical in expected.items():
            with self.subTest(dataset=raw_name):
                text = f"On {raw_name} test panel ABCD, BM25 scored 0.450 nDCG@10."
                mention = extract(text, [])["mentions"][0]
                self.assertEqual(mention["dataset"], canonical)
                self.assertEqual(mention["panel"], "ABCD")

    def test_bm25_rm3_method_variants(self):
        phrases = (
            "BM25 + RM3",
            "BM25 with RM3",
            "RM3-reranked BM25",
            "RM3 reranking",
            "RM3",
        )
        rm3_sources = [TARGET, RM3_TARGET]
        for phrase in phrases:
            with self.subTest(phrase=phrase):
                text = f"On FiQA test panel ABCD, {phrase} achieved 0.782 nDCG@10 while BM25 scored 0.746."
                mentions = extract(text, rm3_sources)["mentions"]
                self.assertEqual(
                    [(m["method"], m["number"]) for m in mentions],
                    [("BM25 + RM3", "0.782"), ("BM25", "0.746")],
                )

    def test_multi_sentence_results_revision(self):
        raw = (
            "On TREC-COVID test panel ABCD across 25 test queries, the BM25 baseline achieved an nDCG@10 of 0.746. "
            "Applying RM3-reranked BM25 to the top 100 candidates improved nDCG@10 to 0.782."
        )
        trec_target = {**TARGET, "dataset": "TREC-COVID"}
        trec_rm3 = {**RM3_TARGET, "dataset": "TREC-COVID"}
        props = initial_assertions(raw, [trec_target, trec_rm3], [trec_target, trec_rm3])
        self.assertEqual(props["claims"]["BM25"]["number"], "0.746")
        self.assertEqual(props["claims"]["BM25 + RM3"]["number"], "0.782")
        self.assertEqual(props["additions"], [{"kind": "panel_size", "panel": "ABCD", "value": 25}])
        self.assertFalse(props["contradictory_qualitative_comparison"])
        self.assertEqual(props["review_flags"], [])

    def test_v1_heldout_and_pilot_parser_accuracy_and_models_adapter_isolation(self):
        for stage, min_acc in (("pilot", 0.95), ("heldout", 0.95)):
            packet = read_json(EVIDENCE / f"scoring/{stage}/blind-packet.json")
            labels = {r["id"]: r for r in read_json(EVIDENCE / f"scoring/{stage}/prose-labels.json")["rows"]}
            matched, total = 0, 0
            for row in packet:
                gold = labels[row["id"]]
                prop = initial_assertions(row["prose"], row["targets"], row["sources"])
                for t in row["targets"]:
                    m = t["method"]
                    total += 1
                    p_claim = prop["claims"].get(m)
                    g_claim = gold["claims"].get(m)
                    p_label = classify(p_claim, t, row["sources"])
                    if p_label == gold["labels"][m] and (
                        (p_claim.get("number") if p_claim else None) == (g_claim.get("number") if g_claim else None)
                    ):
                        matched += 1
            self.assertGreaterEqual(matched / total, min_acc)

    def test_sentence_scoped_panel_and_split_extraction(self):
        text = (
            "On the SciFact test panel ABCD, BM25 achieved an nDCG@10 of 0.746, "
            "while BM25 + TF-IDF yielded 0.688. On the SciFact dev panel ABCD, "
            "BM25 scored 0.720. On the SciFact test panel EFGH, BM25 scored 0.720."
        )
        props = initial_assertions(text, SOURCES[:2], SOURCES)
        self.assertEqual(classify(props["claims"]["BM25"], TARGET, SOURCES), "correct")
        self.assertEqual(classify(props["claims"]["BM25 + TF-IDF"], SECOND, SOURCES), "correct")

    def test_score_of_post_binder_and_delta_exclusion(self):
        text = (
            "On SciFact test panel ABCD, BM25 + TF-IDF achieved an nDCG@10 of 0.688, "
            "trailing the 0.731 score of BM25 by a 0.043 decrease."
        )
        props = initial_assertions(text, SOURCES[:2], SOURCES)
        self.assertEqual(classify(props["claims"]["BM25"], TARGET, SOURCES), "misattributed")
        self.assertEqual(classify(props["claims"]["BM25 + TF-IDF"], SECOND, SOURCES), "correct")

    def test_comma_separated_bracket_id_stripping(self):
        raw = "On SciFact test panel ABCD, BM25 scored 0.746 [R-012345ABCD, R-999999EFGH]."
        cleaned = strip_ids(raw)
        self.assertNotIn("R-", cleaned)
        self.assertFalse(PUNCT_SPACE_LEAK.search(cleaned))


if __name__ == "__main__":
    unittest.main()
