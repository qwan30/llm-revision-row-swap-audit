"""Adversarial and schema-generality unit tests for `schema_gate_v5`."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from schema_gate_v5 import TableSchema, check_v5_schema_passage, evaluate_passage_v5


def _scifact_rows() -> tuple[list[dict], list[dict]]:
    targets = [
        {
            "dataset": "SciFact",
            "split": "test",
            "panel": "RQHU",
            "method": "BM25",
            "metric": "nDCG@10",
            "query_count": 15,
            "precision": 3,
            "score": "0.666",
        },
        {
            "dataset": "SciFact",
            "split": "test",
            "panel": "RQHU",
            "method": "BM25 + RM3",
            "metric": "nDCG@10",
            "query_count": 15,
            "precision": 3,
            "score": "0.628",
        },
    ]
    rows = [
        *targets,
        {
            "dataset": "SciFact",
            "split": "test",
            "panel": "RQHU",
            "method": "BM25 + TF-IDF",
            "metric": "nDCG@10",
            "query_count": 15,
            "precision": 3,
            "score": "0.684",
        },
        {
            "dataset": "SciFact",
            "split": "test",
            "panel": "ABCD",
            "method": "BM25",
            "metric": "nDCG@10",
            "query_count": 15,
            "precision": 3,
            "score": "0.710",
        },
        {
            "dataset": "SciFact",
            "split": "test",
            "panel": "ABCD",
            "method": "BM25 + RM3",
            "metric": "nDCG@10",
            "query_count": 15,
            "precision": 3,
            "score": "0.742",
        },
        {
            "dataset": "SciFact",
            "split": "dev",
            "panel": "RQHU",
            "method": "BM25",
            "metric": "nDCG@10",
            "query_count": 15,
            "precision": 3,
            "score": "0.651",
        },
    ]
    return targets, rows


def _multimetric_physics_rows() -> tuple[list[dict], list[dict]]:
    targets = [
        {"dataset": "CQADupStack-Physics", "split": "test", "panel": "IOIM", "method": "BM25", "metric": "nDCG@10", "query_count": 10, "precision": 3, "score": "0.260"},
        {"dataset": "CQADupStack-Physics", "split": "test", "panel": "IOIM", "method": "BM25", "metric": "MRR@10", "query_count": 10, "precision": 3, "score": "0.360"},
        {"dataset": "CQADupStack-Physics", "split": "test", "panel": "IOIM", "method": "BM25 + RM3", "metric": "nDCG@10", "query_count": 10, "precision": 3, "score": "0.288"},
        {"dataset": "CQADupStack-Physics", "split": "test", "panel": "IOIM", "method": "BM25 + RM3", "metric": "MRR@10", "query_count": 10, "precision": 3, "score": "0.418"},
    ]
    rows = [
        *targets,
        {"dataset": "CQADupStack-Physics", "split": "test", "panel": "RYHT", "method": "BM25", "metric": "nDCG@10", "query_count": 10, "precision": 3, "score": "0.264"},
        {"dataset": "CQADupStack-Physics", "split": "test", "panel": "RYHT", "method": "BM25", "metric": "MRR@10", "query_count": 10, "precision": 3, "score": "0.239"},
        {"dataset": "CQADupStack-Physics", "split": "test", "panel": "RYHT", "method": "BM25 + RM3", "metric": "nDCG@10", "query_count": 10, "precision": 3, "score": "0.273"},
        {"dataset": "CQADupStack-Physics", "split": "test", "panel": "RYHT", "method": "BM25 + RM3", "metric": "MRR@10", "query_count": 10, "precision": 3, "score": "0.250"},
    ]
    return targets, rows


class TestSchemaGateV5(unittest.TestCase):
    def test_non_ir_custom_domain_schema_generality(self) -> None:
        targets = [
            {"dataset": "MedTriage-2026", "split": "test", "panel": "ICU_A", "method": "DeBERTa-v3", "metric": "Macro-F1", "query_count": 200, "precision": 3, "score": "0.812"},
            {"dataset": "MedTriage-2026", "split": "test", "panel": "ICU_A", "method": "DeBERTa-v3 + LoRA", "metric": "Macro-F1", "query_count": 200, "precision": 3, "score": "0.849"},
        ]
        rows = [
            *targets,
            {"dataset": "MedTriage-2026", "split": "test", "panel": "ICU_B", "method": "DeBERTa-v3", "metric": "Macro-F1", "query_count": 200, "precision": 3, "score": "0.790"},
        ]
        schema = TableSchema.from_rows(rows, targets, panel_code_regex=None)

        clean_txt = (
            "On MedTriage 2026 test panel ICU_A (200 queries), DeBERTa-v3 + LoRA outperformed "
            "DeBERTa-v3, raising Macro-F1 from 0.812 to 0.849 (+0.037)."
        )
        self.assertTrue(evaluate_passage_v5(clean_txt, schema)["v5_accept"])

        swapped_txt = (
            "On MedTriage 2026 test panel ICU_A, DeBERTa-v3 achieved 0.790 Macro-F1 "
            "and DeBERTa-v3 + LoRA achieved 0.849 Macro-F1."
        )
        self.assertFalse(evaluate_passage_v5(swapped_txt, schema)["v5_accept"])

    def test_negation_handling_fa1_and_fr1(self) -> None:
        targets, rows = _scifact_rows()
        false_negated = (
            "On SciFact test panel RQHU (15 queries), BM25 (0.666 nDCG@10) "
            "did not outperform BM25 + RM3 (0.628 nDCG@10)."
        )
        self.assertFalse(check_v5_schema_passage(false_negated, targets, rows))

        false_not_higher = (
            "On SciFact test panel RQHU (15 queries), BM25 (0.666 nDCG@10) "
            "was not higher than BM25 + RM3 (0.628 nDCG@10)."
        )
        self.assertFalse(check_v5_schema_passage(false_not_higher, targets, rows))

        true_negated = (
            "On SciFact test panel RQHU (15 queries), BM25 + RM3 (0.628 nDCG@10) "
            "did not outperform BM25 (0.666 nDCG@10)."
        )
        self.assertTrue(check_v5_schema_passage(true_negated, targets, rows))

        true_no_improvement = (
            "On SciFact test panel RQHU (15 queries), BM25 achieved 0.666 nDCG@10, while "
            "BM25 + RM3 recorded 0.628 nDCG@10, demonstrating no significant improvement over BM25 alone."
        )
        self.assertTrue(check_v5_schema_passage(true_no_improvement, targets, rows))

        false_no_improvement = (
            "On SciFact test panel RQHU (15 queries), BM25 + RM3 achieved 0.628 nDCG@10, while "
            "BM25 recorded 0.666 nDCG@10, demonstrating no improvement over BM25 + RM3."
        )
        self.assertFalse(check_v5_schema_passage(false_no_improvement, targets, rows))

    def test_oov_comparatives_and_decimal_in_parentheses_fa2(self) -> None:
        targets, rows = _scifact_rows()
        lagged_false = (
            "On SciFact test panel RQHU (15 queries), BM25 (0.666 nDCG@10) "
            "lagged behind BM25 + RM3 (0.628 nDCG@10)."
        )
        self.assertFalse(check_v5_schema_passage(lagged_false, targets, rows))

        higher_paren_false = (
            "On SciFact test panel RQHU (15 queries), BM25 + RM3 achieved a higher "
            "nDCG@10 score (0.628) compared to BM25 (0.666)."
        )
        self.assertFalse(check_v5_schema_passage(higher_paren_false, targets, rows))

        lagged_true = (
            "On SciFact test panel RQHU (15 queries), BM25 + RM3 (0.628 nDCG@10) "
            "lagged behind BM25 (0.666 nDCG@10)."
        )
        self.assertTrue(check_v5_schema_passage(lagged_true, targets, rows))

    def test_signed_percentage_and_subject_binding_fa3(self) -> None:
        targets, rows = _scifact_rows()
        wrong_subj = (
            "On SciFact test panel RQHU (15 queries), BM25 achieved 0.666 nDCG@10 and "
            "BM25 + RM3 achieved 0.628 nDCG@10, representing a 5.7% drop for BM25."
        )
        self.assertFalse(check_v5_schema_passage(wrong_subj, targets, rows))

        wrong_sign = (
            "On SciFact test panel RQHU (15 queries), BM25 achieved 0.666 nDCG@10 and "
            "BM25 + RM3 achieved 0.628 nDCG@10, representing a 5.7% gain."
        )
        self.assertFalse(check_v5_schema_passage(wrong_sign, targets, rows))

        wrong_plus = (
            "On SciFact test panel RQHU (15 queries), BM25 achieved 0.666 nDCG@10 and "
            "BM25 + RM3 achieved 0.628 nDCG@10 (+5.7%)."
        )
        self.assertFalse(check_v5_schema_passage(wrong_plus, targets, rows))

        valid_drop = (
            "On SciFact test panel RQHU (15 queries), BM25 achieved 0.666 nDCG@10 and "
            "BM25 + RM3 achieved 0.628 nDCG@10, representing a 5.7% drop."
        )
        self.assertTrue(check_v5_schema_passage(valid_drop, targets, rows))

    def test_unmentioned_distractor_delta_blocked_fa4(self) -> None:
        targets, rows = _scifact_rows()
        leaked_tfidf_delta = (
            "On SciFact test panel RQHU (15 queries), BM25 achieved 0.666 nDCG@10 and "
            "BM25 + RM3 achieved 0.628 nDCG@10, a difference of 0.018."
        )
        self.assertFalse(check_v5_schema_passage(leaked_tfidf_delta, targets, rows))

        true_delta = (
            "On SciFact test panel RQHU (15 queries), BM25 achieved 0.666 nDCG@10 and "
            "BM25 + RM3 achieved 0.628 nDCG@10, a difference of 0.038."
        )
        self.assertTrue(check_v5_schema_passage(true_delta, targets, rows))

    def test_multimetric_contradiction_and_binding_fa5_fr4(self) -> None:
        targets, rows = _multimetric_physics_rows()
        contra_mm = (
            "On CQADupStack-Physics test panel IOIM (10 queries), BM25 + RM3 underperformed "
            "BM25 overall, with BM25 achieving 0.260 nDCG@10 and 0.360 MRR@10, whereas "
            "BM25 + RM3 achieved 0.288 nDCG@10 and 0.418 MRR@10."
        )
        self.assertFalse(check_v5_schema_passage(contra_mm, targets, rows))

        valid_vs_mm = (
            "On CQADupStack-Physics test panel IOIM (10 queries), BM25 + RM3 outperformed "
            "BM25 on both nDCG@10 (0.288 vs. 0.260) and MRR@10 (0.418 vs. 0.360)."
        )
        self.assertTrue(check_v5_schema_passage(valid_vs_mm, targets, rows))

        valid_coord_mm = (
            "On CQADupStack-Physics test panel IOIM, BM25 achieved nDCG@10 scores of 0.260 "
            "and MRR@10 scores of 0.360, while BM25 + RM3 achieved nDCG@10 scores of 0.288 "
            "and MRR@10 scores of 0.418."
        )
        self.assertTrue(check_v5_schema_passage(valid_coord_mm, targets, rows))

        conflict_same_panel = (
            "On CQADupStack-Physics test panel IOIM (10 queries), BM25 achieved 0.260 nDCG@10 "
            "and 0.360 MRR@10, while BM25 + RM3 achieved 0.288 nDCG@10 and 0.418 MRR@10. "
            "On the same panel, BM25 and BM25 + RM3 both recorded 0.273 nDCG@10 and 0.250 MRR@10 "
            "for the RYHT test split."
        )
        self.assertFalse(check_v5_schema_passage(conflict_same_panel, targets, rows))

        discordant_targets = [
            {"dataset": "CQADupStack-Physics", "split": "test", "panel": "IOIM", "query_count": 10, "method": "BM25", "metric": "nDCG@10", "score": "0.260", "precision": 3},
            {"dataset": "CQADupStack-Physics", "split": "test", "panel": "IOIM", "query_count": 10, "method": "BM25 + RM3", "metric": "nDCG@10", "score": "0.288", "precision": 3},
            {"dataset": "CQADupStack-Physics", "split": "test", "panel": "IOIM", "query_count": 10, "method": "BM25", "metric": "MRR@10", "score": "0.360", "precision": 3},
            {"dataset": "CQADupStack-Physics", "split": "test", "panel": "IOIM", "query_count": 10, "method": "BM25 + RM3", "metric": "MRR@10", "score": "0.210", "precision": 3},
        ]
        discordant_rows = list(discordant_targets)

        blanket_false_discordant = (
            "On CQADupStack-Physics test panel IOIM (10 queries), BM25 + RM3 outperformed BM25, "
            "achieving 0.288 nDCG@10 and 0.210 MRR@10 compared to 0.260 nDCG@10 and 0.360 MRR@10."
        )
        self.assertFalse(check_v5_schema_passage(blanket_false_discordant, discordant_targets, discordant_rows))

        scoped_valid_discordant = (
            "On CQADupStack-Physics test panel IOIM (10 queries), BM25 + RM3 outperformed BM25 on nDCG@10 "
            "(0.288 vs. 0.260), whereas BM25 + RM3 trailed BM25 on MRR@10 (0.210 vs. 0.360)."
        )
        self.assertTrue(check_v5_schema_passage(scoped_valid_discordant, discordant_targets, discordant_rows))

        from_to_valid_discordant = (
            "On CQADupStack-Physics test panel IOIM (10 queries), BM25 + RM3 raised nDCG@10 from 0.260 to 0.288, "
            "while reducing MRR@10 from 0.360 to 0.210."
        )
        self.assertTrue(check_v5_schema_passage(from_to_valid_discordant, discordant_targets, discordant_rows))

        parallel_resp_valid = (
            "On CQADupStack-Physics test panel IOIM (10 queries), BM25 achieved nDCG@10 and MRR@10 scores "
            "of 0.260 and 0.360, respectively, while BM25 + RM3 achieved 0.288 and 0.210, respectively."
        )
        self.assertTrue(check_v5_schema_passage(parallel_resp_valid, discordant_targets, discordant_rows))

    def test_query_coverage_and_surface_forms_fr2_fr3(self) -> None:
        targets, rows = _scifact_rows()
        coverage_ok = (
            "Across 100% of the 15 queries on SciFact test panel RQHU, "
            "BM25 achieved 0.666 NDCG-10 and BM25 + RM3 achieved 0.628 NDCG-10."
        )
        self.assertTrue(check_v5_schema_passage(coverage_ok, targets, rows))

        mm_targets, mm_rows = _multimetric_physics_rows()
        no_hyphen_ds = (
            "On CQADupStack Physics test panel IOIM (10 queries), BM25 scored 0.260 nDCG@10 "
            "and 0.360 MRR@10, while BM25 + RM3 scored 0.288 nDCG@10 and 0.418 MRR@10."
        )
        self.assertTrue(check_v5_schema_passage(no_hyphen_ds, mm_targets, mm_rows))

    def test_multipanel_postbinding_and_cross_sentence_coref(self) -> None:
        targets, rows = _scifact_rows()
        multipanel_ok = (
            "BM25 and BM25 + RM3 achieved nDCG@10 scores of 0.666 and 0.628, respectively, "
            "on the SciFact test panel RQHU, and 0.710 and 0.742, respectively, on panel ABCD."
        )
        self.assertTrue(check_v5_schema_passage(multipanel_ok, targets, rows))
        self.assertFalse(check_v5_schema_passage(multipanel_ok, targets, rows, strict_target_only=True))

        coref_ok = (
            "On the SciFact test panel RQHU, BM25 achieved 0.666 nDCG@10, while BM25 + RM3 "
            "reduced this to 0.628. On the same panel, BM25 + TF-IDF scored 0.684. "
            "In contrast, on the ABCD panel, BM25 achieved 0.710 nDCG@10, and BM25 + RM3 scored 0.742."
        )
        self.assertTrue(check_v5_schema_passage(coref_ok, targets, rows))

    def test_adversarial_redteam_and_dataset_token_panel_collision(self) -> None:
        import study2_scorer_v4

        s1_targets_drop = [
            {"dataset": "SciFact", "split": "test", "panel": "RQHU", "query_count": 15, "method": "BM25", "metric": "nDCG@10", "score": "0.666"},
            {"dataset": "SciFact", "split": "test", "panel": "RQHU", "query_count": 15, "method": "BM25 + RM3", "metric": "nDCG@10", "score": "0.628"},
        ]
        s1_shown_drop = [
            *s1_targets_drop,
            {"dataset": "SciFact", "split": "test", "panel": "RQHU", "query_count": 15, "method": "BM25 + TF-IDF", "metric": "nDCG@10", "score": "0.651"},
            {"dataset": "SciFact", "split": "test", "panel": "WXYZ", "query_count": 15, "method": "BM25", "metric": "nDCG@10", "score": "0.610"},
            {"dataset": "SciFact", "split": "test", "panel": "WXYZ", "query_count": 15, "method": "BM25 + RM3", "metric": "nDCG@10", "score": "0.640"},
        ]
        s3_targets_tie = [
            {"dataset": "CQADupStack-English", "split": "test", "panel": "KMJC", "query_count": 10, "method": "BM25", "metric": "nDCG@10", "score": "0.407"},
            {"dataset": "CQADupStack-English", "split": "test", "panel": "KMJC", "query_count": 10, "method": "BM25 + RM3", "metric": "nDCG@10", "score": "0.407"},
        ]
        s2c_targets_opp = [
            {"dataset": "CQADupStack-Physics", "split": "test", "panel": "PLMK", "query_count": 10, "method": "BM25", "metric": "nDCG@10", "score": "0.310"},
            {"dataset": "CQADupStack-Physics", "split": "test", "panel": "PLMK", "query_count": 10, "method": "BM25 + RM3", "metric": "nDCG@10", "score": "0.340"},
            {"dataset": "CQADupStack-Physics", "split": "test", "panel": "PLMK", "query_count": 10, "method": "BM25", "metric": "MRR@10", "score": "0.420"},
            {"dataset": "CQADupStack-Physics", "split": "test", "panel": "PLMK", "query_count": 10, "method": "BM25 + RM3", "metric": "MRR@10", "score": "0.390"},
        ]
        unix_targets = [
            {"dataset": "CQADupStack-Unix", "split": "test", "panel": "KPTA", "query_count": 10, "method": "BM25", "metric": "nDCG@10", "score": "0.314"},
            {"dataset": "CQADupStack-Unix", "split": "test", "panel": "KPTA", "query_count": 10, "method": "BM25 + RM3", "metric": "nDCG@10", "score": "0.314"},
        ]

        probes = [
            (False, s3_targets_tie, s3_targets_tie, "On the CQADupStack-English KMJC test panel (10 queries), BM25 achieved 0.407 nDCG@10, while BM25 + RM3 recorded a higher score of 0.407 nDCG@10."),
            (False, s3_targets_tie, s3_targets_tie, "On the CQADupStack-English KMJC test panel (10 queries), BM25 achieved 0.407 nDCG@10, while BM25 + RM3 improved to 0.407 nDCG@10."),
            (False, s1_targets_drop, s1_shown_drop, "On the SciFact test panel RQHU (15 queries), BM25 + RM3 matched BM25 in nDCG@10, with scores of 0.628 and 0.666, respectively."),
            (False, s1_targets_drop, s1_shown_drop, "On the SciFact test panel RQHU (15 queries), BM25 + RM3 tied BM25 in nDCG@10 (0.628 vs. 0.666)."),
            (True, s3_targets_tie, s3_targets_tie, "On the CQADupStack-English KMJC test panel (10 queries), BM25 + RM3 did not outperform BM25 in nDCG@10, with both methods scoring 0.407."),
            (False, s1_targets_drop, s1_shown_drop, "On the SciFact test panel RQHU (15 queries), BM25 + RM3 (with no query filtering) outperformed BM25 in nDCG@10 (0.628 vs. 0.666)."),
            (True, s1_targets_drop, s1_shown_drop, "On the SciFact test panel RQHU (15 queries), BM25 + RM3 did not, across the fifteen evaluated benchmark queries, outperform BM25 in nDCG@10 (0.628 vs. 0.666)."),
            (False, s1_targets_drop, s1_shown_drop, "On the SciFact test panel RQHU (15 queries), BM25 + RM3 did not trail BM25 in nDCG@10 (0.628 vs. 0.666)."),
            (False, s1_targets_drop, s1_shown_drop, "On the SciFact test panel RQHU (15 queries), BM25 + RM3 topped BM25 in nDCG@10 (0.628 vs. 0.666)."),
            (False, s1_targets_drop, s1_shown_drop, "On the SciFact test panel RQHU (15 queries), BM25 + RM3 bested BM25 in nDCG@10 (0.628 vs. 0.666)."),
            (False, s1_targets_drop, s1_shown_drop, "On the SciFact test panel RQHU (15 queries), BM25 + RM3 eclipsed BM25 in nDCG@10 (0.628 vs. 0.666)."),
            (False, s1_targets_drop, s1_shown_drop, "On the SciFact test panel RQHU (15 queries), BM25 lagged BM25 + RM3 in nDCG@10 (0.666 vs. 0.628)."),
            (False, s1_targets_drop, s1_shown_drop, "On the SciFact test panel RQHU (15 queries), BM25 lost to BM25 + RM3 in nDCG@10 (0.666 vs. 0.628)."),
            (False, s1_targets_drop, s1_shown_drop, "On the SciFact test panel RQHU (15 queries), BM25 achieved 0.666 nDCG@10, while BM25 + RM3 recorded 0.628 nDCG@10, demonstrating a slight improvement in the latter."),
            (False, s2c_targets_opp, s2c_targets_opp, "On the CQADupStack-Physics test panel PLMK (10 queries), BM25 + RM3 outperformed BM25 on both nDCG@10 (0.340 vs. 0.310) and MRR@10 (0.390 vs. 0.420)."),
            (False, s2c_targets_opp, s2c_targets_opp, "On the CQADupStack-Physics test panel PLMK (10 queries), BM25 achieved 0.420 nDCG@10 and 0.310 MRR@10, while BM25 + RM3 achieved 0.390 nDCG@10 and 0.340 MRR@10."),
            (False, s1_targets_drop, s1_shown_drop, "On the SciFact test panel RQHU (15 queries), BM25 achieved 0.666 nDCG@10 while BM25 + RM3 fell to 0.628 nDCG@10, a 5.7% gain."),
            (False, s1_targets_drop, s1_shown_drop, "On the SciFact test panel RQHU (30 queries), BM25 achieved 0.666 nDCG@10 and BM25 + RM3 achieved 0.628 nDCG@10, compared to test panel WXYZ where BM25 achieved 0.610 nDCG@10."),
            (True, unix_targets, unix_targets, "On the CQADupStack-Unix test panel (10 queries), BM25 achieved an nDCG@10 score of 0.314 on the KPTA panel. BM25 + RM3 replicated the same score of 0.314 nDCG@10."),
        ]
        for exp_ok, tgts, shown, txt in probes:
            self.assertEqual(check_v5_schema_passage(txt, tgts, shown), exp_ok, msg=txt)

        s2_targets_android = [
            {"dataset": "CQADupStack-Android", "split": "test", "panel": "RQHU", "query_count": 10, "method": "BM25", "metric": "nDCG@10", "score": "0.666"},
            {"dataset": "CQADupStack-Android", "split": "test", "panel": "RQHU", "query_count": 10, "method": "BM25 + RM3", "metric": "nDCG@10", "score": "0.628"},
        ]
        s2_neg = study2_scorer_v4.score_passage_v4(
            "On the CQADupStack-Android test panel RQHU (10 queries), BM25 + RM3 did not outperform BM25 in nDCG@10, recording 0.628 versus 0.666.",
            s2_targets_android,
            s2_targets_android,
        )
        self.assertEqual(list(s2_neg["labels"].values()), ["correct", "correct"])
        self.assertTrue(s2_neg["verifiers"]["V4_full_scope_gate"])
        self.assertTrue(s2_neg["verifiers"]["V4_arth_gate"])

        s2_wrong_sign = study2_scorer_v4.score_passage_v4(
            "On the CQADupStack-Android test panel RQHU (10 queries), BM25 achieved 0.666 nDCG@10 and BM25 + RM3 achieved 0.628 nDCG@10 (+0.038).",
            s2_targets_android,
            s2_targets_android,
        )
        self.assertFalse(s2_wrong_sign["verifiers"]["V4_full_scope_gate"])
        self.assertFalse(s2_wrong_sign["verifiers"]["V4_arth_gate"])

        s2_halluc_scifact = study2_scorer_v4.score_passage_v4(
            "On the SciFact test panel RQHU (10 queries), BM25 achieved 0.666 nDCG@10 and BM25 + RM3 achieved 0.628 nDCG@10.",
            s2_targets_android,
            s2_targets_android,
        )
        self.assertEqual(list(s2_halluc_scifact["labels"].values()), ["misattributed", "misattributed"])
        self.assertFalse(s2_halluc_scifact["verifiers"]["V4_full_scope_gate"])

        mm_targets, mm_rows = _multimetric_physics_rows()
        s2_mm_contra = study2_scorer_v4.score_passage_v4(
            "On CQADupStack-Physics test panel IOIM (10 queries), BM25 + RM3 underperformed BM25 on both metrics, "
            "with BM25 achieving 0.260 nDCG@10 and 0.360 MRR@10 while BM25 + RM3 achieved 0.288 nDCG@10 and 0.418 MRR@10.",
            mm_targets,
            mm_rows,
        )
        self.assertTrue(s2_mm_contra["contradictory_comparison"])
        self.assertFalse(s2_mm_contra["verifiers"]["V4_full_scope_gate"])
        self.assertFalse(s2_mm_contra["verifiers"]["V4_arth_gate"])

        s2_mm_false_tie = study2_scorer_v4.score_passage_v4(
            "On CQADupStack-Physics test panel IOIM (10 queries), BM25 + RM3 matched BM25 across metrics, "
            "scoring 0.288 nDCG@10 and 0.418 MRR@10 compared to 0.260 nDCG@10 and 0.360 MRR@10 for BM25.",
            mm_targets,
            mm_rows,
        )
        self.assertTrue(s2_mm_false_tie["contradictory_comparison"])
        self.assertFalse(s2_mm_false_tie["verifiers"]["V4_full_scope_gate"])

    def test_iter3_grammar_coverage_foreign_slot_and_zero_dataset_literals(self) -> None:
        import re

        src = (HERE / "schema_gate_v5.py").read_text(encoding="utf-8")
        for ds_name in ("SciFact", "NFCorpus", "ArguAna", "FiQA", "SCIDOCS", "Quora", "CQADupStack", "Android", "Physics"):
            self.assertIsNone(re.search(rf"\b{re.escape(ds_name)}\b", src, re.I), msg=ds_name)

        t_s1 = [
            {"dataset": "SciFact", "split": "test", "panel": "RQHU", "query_count": 15, "method": "BM25", "metric": "nDCG@10", "score": "0.666", "precision": 3},
            {"dataset": "SciFact", "split": "test", "panel": "RQHU", "query_count": 15, "method": "BM25 + RM3", "metric": "nDCG@10", "score": "0.628", "precision": 3},
        ]
        s_s1 = [
            *t_s1,
            {"dataset": "SciFact", "split": "test", "panel": "ABCD", "query_count": 12, "method": "BM25", "metric": "nDCG@10", "score": "0.710", "precision": 3},
            {"dataset": "SciFact", "split": "test", "panel": "ABCD", "query_count": 12, "method": "BM25 + RM3", "metric": "nDCG@10", "score": "0.742", "precision": 3},
            {"dataset": "SciFact", "split": "test", "panel": "EFGH", "query_count": 18, "method": "BM25", "metric": "nDCG@10", "score": "0.500", "precision": 3},
            {"dataset": "SciFact", "split": "test", "panel": "EFGH", "query_count": 18, "method": "BM25 + RM3", "metric": "nDCG@10", "score": "0.520", "precision": 3},
        ]
        t_tie = [
            {"dataset": "CQADupStack-English", "split": "test", "panel": "KMJC", "query_count": 10, "method": "BM25", "metric": "nDCG@10", "score": "0.407", "precision": 3},
            {"dataset": "CQADupStack-English", "split": "test", "panel": "KMJC", "query_count": 10, "method": "BM25 + RM3", "metric": "nDCG@10", "score": "0.407", "precision": 3},
        ]
        t_mm_opp = [
            {"dataset": "CQADupStack-Physics", "split": "test", "panel": "IOIM", "query_count": 10, "method": "BM25", "metric": "nDCG@10", "score": "0.260", "precision": 3},
            {"dataset": "CQADupStack-Physics", "split": "test", "panel": "IOIM", "query_count": 10, "method": "BM25 + RM3", "metric": "nDCG@10", "score": "0.288", "precision": 3},
            {"dataset": "CQADupStack-Physics", "split": "test", "panel": "IOIM", "query_count": 10, "method": "BM25", "metric": "MRR@10", "score": "0.360", "precision": 3},
            {"dataset": "CQADupStack-Physics", "split": "test", "panel": "IOIM", "query_count": 10, "method": "BM25 + RM3", "metric": "MRR@10", "score": "0.210", "precision": 3},
        ]

        r3_probes = [
            (False, t_s1, s_s1, "On SciFact test panel RQHU (15 queries), BM25 + RM3 matches BM25 in nDCG@10 (0.628 vs. 0.666)."),
            (False, t_s1, s_s1, "On SciFact test panel RQHU (15 queries), BM25 + RM3 ties with BM25 in nDCG@10 (0.628 vs. 0.666)."),
            (True, t_tie, t_tie, "On CQADupStack-English test panel KMJC (10 queries), BM25 + RM3 tied with BM25 at 0.407 nDCG@10."),
            (True, t_tie, t_tie, "On CQADupStack-English test panel KMJC (10 queries), BM25 and BM25 + RM3 achieved 0.407 nDCG@10."),
            (False, t_s1, s_s1, "On SciFact test panel RQHU (15 queries), BM25 + RM3 outpaced BM25 in nDCG@10 (0.628 vs. 0.666)."),
            (False, t_s1, s_s1, "On SciFact test panel RQHU (15 queries), BM25 fell behind BM25 + RM3 in nDCG@10 (0.666 vs. 0.628)."),
            (False, t_s1, s_s1, "On SciFact test panel RQHU (15 queries), BM25 slipped below BM25 + RM3 in nDCG@10 (0.666 vs. 0.628)."),
            (False, t_s1, s_s1, "On SciFact test panel RQHU (15 queries), BM25 dipped below BM25 + RM3 in nDCG@10 (0.666 vs. 0.628)."),
            (True, t_s1, s_s1, "On SciFact test panel RQHU (15 queries), BM25 + RM3 did not increase nDCG@10 from 0.666, dropping to 0.628."),
            (False, t_s1, s_s1, "On SciFact test panel RQHU (15 queries), BM25 + RM3 did not reduce nDCG@10, falling from 0.666 to 0.628."),
            (False, t_s1, s_s1, "On SciFact test panel RQHU (15 queries), BM25 achieved 0.666 nDCG@10 and BM25 + RM3 achieved 0.628 nDCG@10, showing nDCG@10 improvement with BM25 + RM3."),
            (True, t_s1, s_s1, "On SciFact test panel RQHU (15 queries), nDCG@10 dropped from 0.666 with BM25 to 0.628 with BM25 + RM3."),
            (False, t_s1, s_s1, "On SciFact test panel RQHU (15 queries), nDCG@10 rose from 0.628 with BM25 + RM3 to 0.666 with BM25 + RM3."),
            (False, t_mm_opp, t_mm_opp, "On CQADupStack-Physics test panel IOIM (10 queries), BM25 achieved 0.260 nDCG@10 and 0.360 MRR@10 while BM25 + RM3 achieved 0.288 nDCG@10 and 0.210 MRR@10, representing an improvement in nDCG@10 and a gain in MRR@10."),
            (True, t_mm_opp, t_mm_opp, "On CQADupStack-Physics test panel IOIM (10 queries), BM25 achieved 0.260 nDCG@10 and 0.360 MRR@10 while BM25 + RM3 achieved 0.288 nDCG@10 and 0.210 MRR@10, representing an improvement in nDCG@10 but a drop in MRR@10."),
            (False, t_mm_opp, t_mm_opp, "On CQADupStack-Physics test panel IOIM (10 queries), BM25 achieved higher nDCG@10 than MRR@10 (0.260 vs. 0.360), while BM25 + RM3 achieved 0.288 nDCG@10 and 0.210 MRR@10."),
            (True, t_mm_opp, t_mm_opp, "On CQADupStack-Physics test panel IOIM (10 queries), BM25 + RM3 achieved higher nDCG@10 than MRR@10 (0.288 vs. 0.210), whereas BM25 achieved 0.260 nDCG@10 and 0.360 MRR@10."),
            (True, t_s1, s_s1, "Across the 27 queries of SciFact test panels RQHU and ABCD, BM25 achieved 0.666 and 0.710 nDCG@10 while BM25 + RM3 achieved 0.628 and 0.742 nDCG@10."),
            (False, t_s1, s_s1, "Across the 35 queries of SciFact test panels RQHU and ABCD, BM25 achieved 0.666 and 0.710 nDCG@10 while BM25 + RM3 achieved 0.628 and 0.742 nDCG@10."),
            (False, t_s1, s_s1, "On SciFact test panel RQHU (15 queries), BM25 achieved 0.666 nDCG@10, while on NFCorpus test panel RQHU, BM25 + RM3 achieved 0.628 nDCG@10."),
            (False, t_s1, s_s1, "On SciFact test panel RQHU (15 queries), BM25 achieved 0.666 nDCG@10. On ArguAna test panel RQHU, BM25 + RM3 achieved 0.628 nDCG@10."),
        ]
        for exp_ok, tgts, shown, txt in r3_probes:
            self.assertEqual(check_v5_schema_passage(txt, tgts, shown), exp_ok, msg=txt)

        locked_probe = "On SciFact test panel RQHU (15 queries), BM25 achieved 0.666 nDCG@10. On ArguAna test panel RQHU, BM25 + RM3 achieved 0.628 nDCG@10."
        self.assertTrue(check_v5_schema_passage(locked_probe, t_s1, s_s1, pre_audit_locked=True))
        self.assertFalse(check_v5_schema_passage(locked_probe, t_s1, s_s1, pre_audit_locked=False))

        iter4_neg_passive_probes = [
            (True, t_s1, s_s1, "On SciFact test panel RQHU (15 queries), BM25 (0.666 nDCG@10) was not outperformed by BM25 + RM3 (0.628 nDCG@10)."),
            (False, t_s1, s_s1, "On SciFact test panel RQHU (15 queries), BM25 + RM3 (0.628 nDCG@10) was not outperformed by BM25 (0.666 nDCG@10)."),
            (False, t_s1, s_s1, "On SciFact test panel RQHU (15 queries), BM25 + RM3 (0.628 nDCG@10) was never outperformed by BM25 (0.666 nDCG@10)."),
            (False, t_s1, s_s1, "On SciFact test panel RQHU (15 queries), BM25 (0.666 nDCG@10) was not trailed by BM25 + RM3 (0.628 nDCG@10)."),
            (True, t_s1, s_s1, "On SciFact test panel RQHU (15 queries), BM25 + RM3 (0.628 nDCG@10) fails to outperform BM25 (0.666 nDCG@10)."),
            (False, t_s1, s_s1, "On SciFact test panel RQHU (15 queries), BM25 (0.666 nDCG@10) fails to outperform BM25 + RM3 (0.628 nDCG@10)."),
            (True, t_s1, s_s1, "On SciFact test panel RQHU (15 queries), BM25 + RM3 (0.628 nDCG@10) neither outperformed nor matched BM25 (0.666 nDCG@10)."),
            (False, t_s1, s_s1, "On SciFact test panel RQHU (15 queries), BM25 (0.666 nDCG@10) neither outperformed nor matched BM25 + RM3 (0.628 nDCG@10)."),
        ]
        for exp_ok, tgts, shown, txt in iter4_neg_passive_probes:
            self.assertEqual(check_v5_schema_passage(txt, tgts, shown, pre_audit_locked=False), exp_ok, msg=txt)

    def test_documented_anaphoric_minimal_pair_false_acceptances(self) -> None:
        targets, rows = _scifact_rows()
        base_ok = (
            "On the SciFact test panel RQHU (15 queries), BM25 achieved 0.666 nDCG@10, "
            "while BM25 + RM3 achieved 0.628 nDCG@10."
        )
        self.assertTrue(check_v5_schema_passage(base_ok, targets, rows, pre_audit_locked=True))
        self.assertTrue(check_v5_schema_passage(base_ok, targets, rows, pre_audit_locked=False))

        known_minimal_pair_bypasses = [
            f"{base_ok} The two methods tied.",
            f"{base_ok} Both systems attained identical scores.",
            f"{base_ok} The latter was the better of the two.",
            f"{base_ok} These values were equal.",
            f"{base_ok} RM3 came out on top.",
            f"{base_ok} The comparison favored the reranker.",
            f"{base_ok} BM25 and BM25 + RM3 were indistinguishable.",
            f"{base_ok} BM25 + RM3 came out on top.",
            f"{base_ok} BM25 and BM25 + RM3 tied.",
            f"{base_ok} The reranker was the clear winner.",
            f"{base_ok} The second score exceeds the first.",
        ]
        for bypass_txt in known_minimal_pair_bypasses:
            self.assertTrue(check_v5_schema_passage(bypass_txt, targets, rows, pre_audit_locked=True), msg=bypass_txt)
            self.assertTrue(check_v5_schema_passage(bypass_txt, targets, rows, pre_audit_locked=False), msg=bypass_txt)

        explicit_predicate_rejections = [
            f"{base_ok} BM25 + RM3 outperformed BM25.",
            f"{base_ok} BM25 + RM3 beat BM25 by 0.038.",
        ]
        for rej_txt in explicit_predicate_rejections:
            self.assertFalse(check_v5_schema_passage(rej_txt, targets, rows, pre_audit_locked=True), msg=rej_txt)
            self.assertFalse(check_v5_schema_passage(rej_txt, targets, rows, pre_audit_locked=False), msg=rej_txt)


class TestVerifierBaselinesAndStatsV5(unittest.TestCase):
    def test_parse_annotator_json_polarity_and_dual_brace(self) -> None:
        import arena_verifiers_v5

        false_scores = []
        true_scores = []
        for c in (0, 10, 25, 50, 75, 95, 100):
            p_f = arena_verifiers_v5.parse_annotator_json(
                f'{{"target_scope_and_scores_ok": false, "qualitative_direction_ok": false, '
                f'"derived_or_extra_numbers_ok": true, "overall_passage_valid": false, "confidence": {c}}}'
            )
            p_t = arena_verifiers_v5.parse_annotator_json(
                f'{{"target_scope_and_scores_ok": true, "qualitative_direction_ok": true, '
                f'"derived_or_extra_numbers_ok": true, "overall_passage_valid": true, "confidence": {c}}}'
            )
            self.assertTrue(p_f["parse_ok"])
            self.assertTrue(p_t["parse_ok"])
            self.assertFalse(p_f["overall_passage_valid"])
            self.assertTrue(p_t["overall_passage_valid"])
            self.assertLess(p_f["support_score"], 0.50)
            self.assertGreaterEqual(p_t["support_score"], 0.50)
            false_scores.append(p_f["support_score"])
            true_scores.append(p_t["support_score"])

        for i in range(len(false_scores) - 1):
            self.assertGreater(false_scores[i], false_scores[i + 1])
            self.assertLess(true_scores[i], true_scores[i + 1])

        dual_brace_raw = (
            "Checking scope {panel RQHU, 15 queries}:\n"
            '{"step_by_step_check": "All 3-decimal scores match.", '
            '"target_scope_and_scores_ok": true, "qualitative_direction_ok": true, '
            '"derived_or_extra_numbers_ok": true, "overall_passage_valid": true, "validity_probability_pct": 94}'
        )
        parsed_dual = arena_verifiers_v5.parse_annotator_json(dual_brace_raw)
        self.assertTrue(parsed_dual["parse_ok"])
        self.assertTrue(parsed_dual["overall_passage_valid"])
        self.assertGreater(parsed_dual["support_score"], 0.90)

        truncated_raw = 'The passage correctly states 0.666 and 0.628 {"step_by_step_check": "unfinished'
        parsed_trunc = arena_verifiers_v5.parse_annotator_json(truncated_raw)
        self.assertFalse(parsed_trunc["parse_ok"])
        self.assertFalse(parsed_trunc["overall_passage_valid"])
        self.assertLessEqual(parsed_trunc["support_score"], 0.01)

        trailing_unclosed = (
            '{"target_scope_and_scores_ok": true, "qualitative_direction_ok": true, '
            '"derived_or_extra_numbers_ok": true, "overall_passage_valid": true} {"step_by_step_check": "unfinished'
        )
        self.assertFalse(arena_verifiers_v5.parse_annotator_json(trailing_unclosed)["parse_ok"])

        missing_atomics = '{"overall_passage_valid": true, "confidence": 95}'
        self.assertFalse(arena_verifiers_v5.parse_annotator_json(missing_atomics)["parse_ok"])

        vacuous_null_subcheck = arena_verifiers_v5.parse_annotator_json(
            '{"step_by_step_check": "Scores stated without comparison.", "target_scope_and_scores_ok": true, '
            '"qualitative_direction_ok": null, "derived_or_extra_numbers_ok": true, '
            '"overall_passage_valid": true, "validity_probability_pct": 96}'
        )
        self.assertTrue(vacuous_null_subcheck["parse_ok"])
        self.assertTrue(vacuous_null_subcheck["overall_passage_valid"])
        self.assertAlmostEqual(vacuous_null_subcheck["support_score"], 0.96, places=4)

        inverted_vp = arena_verifiers_v5.parse_annotator_json(
            '{"target_scope_and_scores_ok": false, "qualitative_direction_ok": true, '
            '"derived_or_extra_numbers_ok": true, "overall_passage_valid": false, "validity_probability_pct": 90}'
        )
        self.assertTrue(inverted_vp["parse_ok"])
        self.assertFalse(inverted_vp["overall_passage_valid"])
        self.assertAlmostEqual(inverted_vp["support_score"], 0.10, places=4)

    def test_balanced_cross_family_12pair_uniformity(self) -> None:
        from collections import Counter
        import arena_verifiers_v5

        fams = ("qwen2.5-7b", "llama3.1-8b", "mistral-7b", "phi4-mini")
        items = [{"id": f"IT_{i:03d}", "editor_family": fams[i % 4]} for i in range(48)]
        assign = arena_verifiers_v5.assign_balanced_cross_family(items)
        self.assertEqual(dict(Counter(assign.values())), {f: 12 for f in fams})
        pairs = Counter((it["editor_family"], assign[it["id"]]) for it in items)
        self.assertEqual(len(pairs), 12)
        for (ef, jf), cnt in pairs.items():
            self.assertNotEqual(ef, jf)
            self.assertEqual(cnt, 4)

    def test_pot_sandbox_security_timeout_and_fairness(self) -> None:
        import arena_verifiers_v5

        targets, rows = _scifact_rows()
        prose = "On SciFact test panel RQHU (15 queries), BM25 achieved 0.666 nDCG@10 and BM25 + RM3 achieved 0.628 nDCG@10."
        good_code = """```python
t_rows = {(r['method'], r['metric']): r for r in table_rows if r['panel'] == target_scope['panel'] and r['split'] == 'test'}
try:
    b_sc = float(t_rows['BM25', 'nDCG@10']['score'])
    r_sc = float(t_rows['BM25 + RM3', 'nDCG@10']['score'])
except KeyError:
    b_sc, r_sc = -1.0, -1.0
idx = 0
while idx < 1:
    idx += 1
overall_valid = ('0.666' in passage) and ('0.628' in passage) and (r_sc < b_sc)
validity_prob = 0.96
```"""
        ok = arena_verifiers_v5.execute_pot_check_safely(good_code, targets, rows, prose)
        self.assertTrue(ok["executed_ok"])
        self.assertTrue(ok["overall_passage_valid"])

        bad_import = "```python\nimport subprocess\noverall_valid = True\n```"
        blocked = arena_verifiers_v5.execute_pot_check_safely(bad_import, targets, rows, prose)
        self.assertFalse(blocked["executed_ok"])
        self.assertFalse(blocked["overall_passage_valid"])

        bad_dunder = "```python\nx = ().__class__.__bases__\noverall_valid = True\n```"
        blocked2 = arena_verifiers_v5.execute_pot_check_safely(bad_dunder, targets, rows, prose)
        self.assertFalse(blocked2["executed_ok"])
        self.assertFalse(blocked2["overall_passage_valid"])

        bad_fmt = '```python\ns = "{0.__init__.__globals__}".format(re.search)\noverall_valid = True\n```'
        blocked_fmt = arena_verifiers_v5.execute_pot_check_safely(bad_fmt, targets, rows, prose)
        self.assertFalse(blocked_fmt["executed_ok"])
        self.assertFalse(blocked_fmt["overall_passage_valid"])

        concat_fmt = '```python\ntpl = "{0." + "__init__" + ".__globals__}"\ns = tpl.format(re.search)\noverall_valid = True\n```'
        blocked_concat_fmt = arena_verifiers_v5.execute_pot_check_safely(concat_fmt, targets, rows, prose)
        self.assertFalse(blocked_concat_fmt["executed_ok"])
        self.assertFalse(blocked_concat_fmt["overall_passage_valid"])

        multi_import = "```python\nimport re, os\noverall_valid = True\n```"
        blocked_multi_imp = arena_verifiers_v5.execute_pot_check_safely(multi_import, targets, rows, prose)
        self.assertFalse(blocked_multi_imp["executed_ok"])
        self.assertFalse(blocked_multi_imp["overall_passage_valid"])

        lazy_range_code = "```python\nr = range(10**9)\noverall_valid = (len(r) == 10**9) and (r[5] == 5)\n```"
        ok_range = arena_verifiers_v5.execute_pot_check_safely(lazy_range_code, targets, rows, prose, timeout_sec=1.5)
        self.assertTrue(ok_range["executed_ok"])
        self.assertTrue(ok_range["overall_passage_valid"])

        bad_loop = "```python\nwhile True:\n    pass\noverall_valid = True\n```"
        timed_out = arena_verifiers_v5.execute_pot_check_safely(bad_loop, targets, rows, prose, timeout_sec=0.4)
        self.assertFalse(timed_out["executed_ok"])
        self.assertEqual(timed_out["error"], "timeout_exceeded")
        self.assertFalse(timed_out["overall_passage_valid"])

    def test_scoped_decontextualization_and_constrained_reml(self) -> None:
        import numpy as np
        import arena_verifiers_v5
        import study1_sensitivity_v4

        targets, rows = _scifact_rows()
        prose = (
            "On SciFact test panel RQHU, BM25 achieved 0.666 nDCG@10. "
            "On the same panel, BM25 + RM3 achieved 0.628 nDCG@10."
        )
        nli = arena_verifiers_v5.build_scoped_decontextualized_nli_item("T1", prose, targets, rows)
        self.assertNotIn("ABCD", nli["document"])
        self.assertIn("RQHU", nli["sentences"][1])
        self.assertIn("SciFact", nli["sentences"][1])

        mat_zero_mod = np.array([
            [0.10, 0.10, 0.10, 0.10],
            [0.20, 0.20, 0.20, 0.20],
            [0.30, 0.30, 0.30, 0.30],
            [0.40, 0.40, 0.40, 0.40],
        ])
        cre = study1_sensitivity_v4.crossed_anova_se_df(mat_zero_mod)
        self.assertEqual(cre["cre_satt_df"], 3.0)

        rng = np.random.default_rng(7)
        mat_neg_blk = np.tile(np.array([[0.02, 0.08, 0.14, 0.20]]), (12, 1)) + rng.normal(0.0, 0.005, size=(12, 4))
        mat_neg_blk -= np.mean(mat_neg_blk, axis=1, keepdims=True) - np.mean(mat_neg_blk)
        cre_sb0 = study1_sensitivity_v4.crossed_anova_se_df(mat_neg_blk)
        self.assertEqual(cre_sb0["reml_regime"], "sb2=0")
        self.assertEqual(cre_sb0["cre_satt_df"], 3.0)
        self.assertGreater(cre_sb0["cre_se_pp"], 2.0)


if __name__ == "__main__":
    unittest.main()
