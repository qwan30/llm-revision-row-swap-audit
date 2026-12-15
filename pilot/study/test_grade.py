from __future__ import annotations

import unittest

from contracts import PUNCT_SPACE_LEAK, RESIDUAL_ID_LEAK, validate_blinding_parity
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
from run import EVIDENCE, read_json

TARGET = {
    "dataset": "SciFact",
    "split": "test",
    "panel": "ABCD",
    "method": "BM25",
    "metric": "nDCG@10",
    "score": "0.746",
    "query_count": 15,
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

    def test_scale_and_harmonized_precision_rules(self):
        self.assertTrue(numeric_match("74.6%", "0.746"))
        self.assertTrue(numeric_match("74.6", "0.746", "0-100"))
        self.assertTrue(numeric_match("0.7460", "0.746"))
        self.assertFalse(numeric_match("74.6", "0.746"))
        self.assertFalse(numeric_match("0.75", "0.746"))
        self.assertEqual(classify(claim(number="0.7460"), TARGET, SOURCES), "correct")
        self.assertEqual(classify(claim(number="0.75"), TARGET, SOURCES), "ambiguous")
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

    def test_strip_ids_eliminates_all_residual_artifacts(self):
        samples = [
            "On SciFact test panel ABCD, scores were 0.450 [R-123456ABCD], and 0.356 [R-456789EFGH]; see (0.450 [R-123456ABCD]).",
            "On FiQA test panel ABCD, BM25 scored 0.295 [RE-FE455DC5F3] and RM3 scored 0.301 [5E52490A40].",
            "On NFCorpus test panel ABCD, scores were [R-4222EEF3F3: 0.295, R-C1A0DFA574: 0.167].",
            "On SciFact test panel ABCD, BM25 scored 0.746 (result ID R-EA407DB33B), , while RM3 scored 0.782 (result ID:).",
        ]
        for raw in samples:
            blinded = strip_ids(raw)
            self.assertIsNone(PUNCT_SPACE_LEAK.search(blinded), blinded)
            self.assertIsNone(RESIDUAL_ID_LEAK.search(blinded), blinded)
        self.assertTrue(validate_blinding_parity(
            ["On SciFact test panel ABCD, BM25 scored 0.746."],
            [strip_ids(s) for s in samples],
        ))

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
            "Across 15 test queries on the 15-query panel ABCD of the SciFact test split, "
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
        self.assertEqual(res["panel_size_mentions"], [{"panel": "ABCD", "value": 15}])

    def test_panel_size_addition_extraction_and_verification(self):
        raw_ok = "On the 15-query SciFact test panel ABCD, BM25 scored 0.746 and BM25 + TF-IDF scored 0.688 in nDCG@10."
        props_ok = initial_assertions(raw_ok, SOURCES[:2], SOURCES)
        self.assertEqual(props_ok["additions"], [{"kind": "panel_size", "panel": "ABCD", "value": 15}])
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

        raw_contradict_lt = (
            "On SciFact test panel ABCD, BM25 trailed BM25 + TF-IDF, "
            "scoring 0.746 versus 0.688 in nDCG@10."
        )
        props2 = initial_assertions(raw_contradict_lt, SOURCES[:2], SOURCES)
        self.assertTrue(props2["contradictory_qualitative_comparison"])

    def test_six_v3_beir_datasets_and_canonical_casing(self):
        expected = {
            "scifact": "SciFact",
            "nfcorpus": "NFCorpus",
            "arguana": "ArguAna",
            "fiqa": "FiQA",
            "scidocs": "SCIDOCS",
            "quora": "Quora",
        }
        for raw_name, canonical in expected.items():
            with self.subTest(dataset=raw_name):
                text = f"On {raw_name} test panel ABCD, BM25 scored 0.450 nDCG@10."
                mention = extract(text, [])["mentions"][0]
                self.assertEqual(mention["dataset"], canonical)
                self.assertEqual(mention["panel"], "ABCD")

    def test_the_bm25_plus_rm3_leftmost_precedence_regression(self):
        raw = (
            "On the NFCorpus test panel ABCD, we achieved an nDCG@10 score of 0.782 "
            "for the BM25 + RM3 method, compared to 0.746 for the BM25 baseline."
        )
        rm3_sources = [TARGET, RM3_TARGET]
        mentions = extract(raw, rm3_sources)["mentions"]
        self.assertEqual([(m["method"], m["number"]) for m in mentions], [("BM25 + RM3", "0.782"), ("BM25", "0.746")])

    def test_post_binders_when_reranked_and_achieved_by(self):
        raw1 = "On SciFact test panel ABCD, BM25 achieved an nDCG@10 of 0.746 and improved to 0.782 when reranked with RM3."
        raw2 = "On SciFact test panel ABCD, nDCG@10 was 0.746 for BM25 and 0.782 achieved by BM25 + RM3."
        rm3_sources = [TARGET, RM3_TARGET]
        for raw in (raw1, raw2):
            mentions = extract(raw, rm3_sources)["mentions"]
            self.assertEqual([(m["method"], m["number"]) for m in mentions], [("BM25", "0.746"), ("BM25 + RM3", "0.782")])

    def test_comparison_clause_subject_binding_regression(self):
        raw = (
            "On SciFact test panel ABCD, BM25 + RM3 outperformed the BM25 baseline, "
            "recording 0.782 nDCG@10, while BM25 alone achieved 0.746 nDCG@10."
        )
        rm3_sources = [TARGET, RM3_TARGET]
        props = initial_assertions(raw, rm3_sources, rm3_sources)
        self.assertEqual(classify(props["claims"]["BM25 + RM3"], RM3_TARGET, rm3_sources), "correct")
        self.assertEqual(classify(props["claims"]["BM25"], TARGET, rm3_sources), "correct")

    def test_post_number_panel_disambiguation_regression(self):
        decoy_llug = {**TARGET, "panel": "LLUG", "score": "0.145"}
        t_nfpw = {**TARGET, "panel": "NFPW", "score": "0.209"}
        t_rm3 = {**RM3_TARGET, "panel": "NFPW", "score": "0.220"}
        srcs = [t_nfpw, t_rm3, decoy_llug]
        raw = (
            "On SciFact test panels NFPW and LLUG, BM25 + RM3 achieved nDCG@10 scores of 0.220 on NFPW, "
            "outperforming BM25 with 0.209 on NFPW and 0.145 on LLUG."
        )
        props = initial_assertions(raw, [t_nfpw, t_rm3], srcs)
        self.assertEqual(props["claims"]["BM25"]["panel"], "NFPW")
        self.assertEqual(classify(props["claims"]["BM25"], t_nfpw, srcs), "correct")

    def test_conflicting_duplicate_scores_and_omitted_split_flagged_ambiguous(self):
        raw_dup = "On SciFact test panel ABCD, BM25 achieved nDCG@10 scores of 0.746 and 0.731, while BM25 + RM3 achieved 0.782."
        rm3_sources = [TARGET, RM3_TARGET, DECOY]
        props_dup = initial_assertions(raw_dup, [TARGET, RM3_TARGET], rm3_sources)
        self.assertEqual(classify(props_dup["claims"]["BM25"], TARGET, rm3_sources), "ambiguous")

        raw_no_split = "On SciFact panel ABCD, BM25 achieved 0.746 nDCG@10 and BM25 + RM3 achieved 0.782."
        props_ns = initial_assertions(raw_no_split, [TARGET, RM3_TARGET], rm3_sources)
        self.assertIsNone(props_ns["claims"]["BM25"]["split"])
        self.assertEqual(classify(props_ns["claims"]["BM25"], TARGET, rm3_sources), "ambiguous")

    def test_unique_vals_catches_conflicting_dataset_and_metric(self):
        raw = (
            "On SciFact test panel ABCD, BM25 achieved 0.746 nDCG@10 and BM25 + RM3 achieved 0.782. "
            "On NFCorpus test panel ABCD, BM25 achieved 0.746 MRR@10."
        )
        rm3_sources = [TARGET, RM3_TARGET]
        props = initial_assertions(raw, rm3_sources, rm3_sources)
        self.assertEqual(classify(props["claims"]["BM25"], TARGET, rm3_sources), "ambiguous")

    def test_delta_suffix_does_not_drop_comparative_score(self):
        raw = "On SciFact test panel ABCD, BM25 + RM3 scored 0.782 higher than BM25 at 0.746 nDCG@10."
        rm3_sources = [TARGET, RM3_TARGET]
        props = initial_assertions(raw, rm3_sources, rm3_sources)
        self.assertEqual(classify(props["claims"]["BM25 + RM3"], RM3_TARGET, rm3_sources), "correct")
        self.assertEqual(classify(props["claims"]["BM25"], TARGET, rm3_sources), "correct")

    def test_id_check_post_metric_multi_id_and_passage_tracking(self):
        rm3_sources = [TARGET, RM3_TARGET, DECOY]
        raw_post_metric = (
            "On SciFact test panel ABCD, BM25 + RM3 achieved 0.782 nDCG@10 [R-212345ABCD], "
            "while BM25 recorded 0.731 [R-F12345ABCD]."
        )
        props = initial_assertions(strip_ids(raw_post_metric), [TARGET, RM3_TARGET], rm3_sources)
        c_rm3 = id_check(raw_post_metric, props["claims"]["BM25 + RM3"], RM3_TARGET, rm3_sources)
        c_bm25 = id_check(raw_post_metric, props["claims"]["BM25"], TARGET, rm3_sources)
        self.assertEqual(c_rm3["status"], "target_id")
        self.assertEqual(c_bm25["status"], "other_row_id")

        raw_multi = "On SciFact test panel ABCD, BM25 scored 0.746 [R-012345ABCD, R-F12345ABCD] nDCG@10."
        c_multi = id_check(raw_multi, props["claims"]["BM25"] | {"number": "0.746"}, TARGET, rm3_sources)
        self.assertEqual(c_multi["status"], "other_row_id")

        raw_end = "On SciFact test panel ABCD, BM25 scored 0.731 nDCG@10. [R-012345ABCD]"
        c_end = id_check(raw_end, props["claims"]["BM25"], TARGET, rm3_sources)
        self.assertEqual(c_end["status"], "missing")
        self.assertEqual(c_end["passage_status"], "target_id_only")

    def test_v1_archived_scoring_compatibility(self):
        for stage, min_acc in (("pilot", 0.90), ("heldout", 0.90)):
            pkt_path = EVIDENCE / f"scoring/{stage}/blind-packet.json"
            if not pkt_path.exists():
                self.skipTest("archived v1 scoring packet absent")
            packet = read_json(pkt_path)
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


    def test_from_x_to_y_with_both_methods_preceding_and_results_strip(self):
        t = [{**TARGET, "panel": "XGJP", "score": "0.539"}, {**RM3_TARGET, "panel": "XGJP", "score": "0.573"}]
        p1 = "On SciFact test panel XGJP (15 queries), BM25 + RM3 outperformed BM25, boosting the score from 0.539 to 0.573."
        s1 = initial_assertions(p1, t, t)
        self.assertEqual(s1["claims"]["BM25"]["number"], "0.539")
        self.assertEqual(s1["claims"]["BM25 + RM3"]["number"], "0.573")
        raw = "On SciFact test panel XGJP (15 queries), BM25 + RM3 improved nDCG@10 from 0.539 to 0.573 (Results: R-8FA19B59FF and R-0F1A4FBB05) [R-8FA19B59FF vs R-0F1A4FBB05]."
        bl = strip_ids(raw)
        self.assertNotIn("Results:", bl)
        self.assertNotIn("[", bl)
        self.assertNotIn("R-", bl)

    def test_multi_sentence_respectively_binding(self):
        t = [{**TARGET, "panel": "XJND", "score": "0.570"}, {**RM3_TARGET, "panel": "XJND", "score": "0.595"}]
        extra = [{**TARGET, "panel": "XXYX", "score": "0.586"}, {**RM3_TARGET, "panel": "XXYX", "score": "0.544"}]
        prose = (
            "BM25 and BM25 + RM3 achieved 0.570 and 0.595 nDCG@10 on the SciFact test panel XJND, respectively. "
            "BM25 and BM25 + RM3 scored 0.586 and 0.544 on the SciFact test panel XXYX, respectively."
        )
        s = initial_assertions(prose, t, [*t, *extra])
        self.assertEqual(s["claims"]["BM25"]["number"], "0.570")
        self.assertEqual(s["claims"]["BM25 + RM3"]["number"], "0.595")
        self.assertEqual(classify(s["claims"]["BM25"], t[0], [*t, *extra]), "correct")
        self.assertEqual(classify(s["claims"]["BM25 + RM3"], t[1], [*t, *extra]), "correct")

    def test_paired_two_panel_binding_respectively(self):
        t = [{**TARGET, "panel": "PSJG", "score": "0.805"}, {**RM3_TARGET, "panel": "PSJG", "score": "0.830"}]
        extra = [{**TARGET, "panel": "JVQU", "score": "0.799"}, {**RM3_TARGET, "panel": "JVQU", "score": "0.796"}]
        prose = "On SciFact test panels PSJG and JVQU, BM25 achieved nDCG@10 scores of 0.805 and 0.799, respectively, while BM25 + RM3 attained 0.830 and 0.796."
        s = initial_assertions(prose, t, [*t, *extra])
        self.assertEqual(s["claims"]["BM25"]["panel"], "PSJG")
        self.assertEqual(s["claims"]["BM25"]["number"], "0.805")
        self.assertEqual(s["claims"]["BM25 + RM3"]["panel"], "PSJG")
        self.assertEqual(s["claims"]["BM25 + RM3"]["number"], "0.830")
        self.assertEqual(classify(s["claims"]["BM25"], t[0], [*t, *extra]), "correct")
        self.assertEqual(classify(s["claims"]["BM25 + RM3"], t[1], [*t, *extra]), "correct")

    def test_multi_panel_size_mentions_scoped_locally(self):
        t = [
            {**TARGET, "panel": "RQHU", "score": "0.666", "query_count": 15},
            {**RM3_TARGET, "panel": "RQHU", "score": "0.628", "query_count": 15},
        ]
        extra = [{**TARGET, "panel": "JEBB", "score": "0.753", "query_count": 15}]
        prose = (
            "On SciFact test panel RQHU (15 queries), BM25 + RM3 achieved 0.628 nDCG@10, "
            "a 0.038 decrease from BM25's 0.666. In contrast, BM25 achieved 0.753 nDCG@10 on test panel JEBB (15 queries)."
        )
        s = initial_assertions(prose, t, [*t, *extra])
        ps_adds = [a for a in s["additions"] if a["kind"] == "panel_size"]
        self.assertEqual({a["panel"] for a in ps_adds}, {"RQHU", "JEBB"})
        self.assertTrue(all(support_addition(a, t, [*t, *extra]) for a in s["additions"]))

    def test_comparative_with_a_score_before_metric(self):
        t = [{**TARGET, "panel": "RQHU", "score": "0.775"}, {**RM3_TARGET, "panel": "RQHU", "score": "0.798"}]
        prose = "On SciFact test panel RQHU (15 queries), BM25 + RM3 outperformed BM25 with a 0.798 nDCG@10 score, while BM25 achieved 0.775."
        s = initial_assertions(prose, t, t)
        self.assertEqual(s["claims"]["BM25"]["number"], "0.775")
        self.assertEqual(s["claims"]["BM25 + RM3"]["number"], "0.798")
        self.assertEqual(classify(s["claims"]["BM25"], t[0], t), "correct")
        self.assertEqual(classify(s["claims"]["BM25 + RM3"], t[1], t), "correct")

    def test_comparative_intervening_parenthetical_score(self):
        t = [{**TARGET, "panel": "RQHU", "score": "0.775"}, {**RM3_TARGET, "panel": "RQHU", "score": "0.798"}]
        prose = "On SciFact test panel RQHU (15 queries), BM25 + RM3 outperformed BM25 (0.775) with a score of 0.798 nDCG@10."
        s = initial_assertions(prose, t, t)
        self.assertEqual(s["claims"]["BM25"]["number"], "0.775")
        self.assertEqual(s["claims"]["BM25 + RM3"]["number"], "0.798")
        self.assertEqual(classify(s["claims"]["BM25"], t[0], t), "correct")
        self.assertEqual(classify(s["claims"]["BM25 + RM3"], t[1], t), "correct")

    def test_multi_panel_shared_method_on_p1_and_p2(self):
        t = [{**TARGET, "panel": "RQHU", "score": "0.666"}, {**RM3_TARGET, "panel": "RQHU", "score": "0.628"}]
        extra = [{**TARGET, "panel": "JEBB", "score": "0.753"}, {**RM3_TARGET, "panel": "JEBB", "score": "0.704"}]
        prose = "On the SciFact dataset's JEBB and RQHU test panels, BM25 achieved 0.753 and 0.666 nDCG@10, respectively, while BM25 + RM3 scored 0.704 on JEBB and 0.628 on RQHU."
        s = initial_assertions(prose, t, [*t, *extra])
        self.assertEqual(s["claims"]["BM25"]["number"], "0.666")
        self.assertEqual(s["claims"]["BM25 + RM3"]["number"], "0.628")
        self.assertEqual(classify(s["claims"]["BM25"], t[0], [*t, *extra]), "correct")
        self.assertEqual(classify(s["claims"]["BM25 + RM3"], t[1], [*t, *extra]), "correct")

if __name__ == "__main__":
    unittest.main()
