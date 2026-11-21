import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from analyze_v2 import (
    adjust_pvalues,
    compute_detailed_contrasts,
    exact_integer_wilcoxon,
    fit_cluster_robust_logistic_glm,
    paired_sign_flip_permutation_p,
    wilson_newcombe_paired_ci,
)
from models_adapter import MODEL_FAMILIES


class AnalyzeStatsTest(unittest.TestCase):
    def test_exact_integer_wilcoxon_eliminates_ieee754_tie_splitting(self):
        diffs_clean = [0.0625, 0.0625, 0.0625, 0.0625, 0.0625, 0.0, 0.0, 0.0]
        diffs_noisy = [0.1875 - 0.125, 0.3125 - 0.25, 0.0625 + 1e-17, 0.0625 - 1e-17, 0.0625, 0.0, 0.0, 0.0]
        s1, p1, nz1 = exact_integer_wilcoxon(diffs_clean)
        s2, p2, nz2 = exact_integer_wilcoxon(diffs_noisy)
        self.assertEqual(nz1, 5)
        self.assertEqual(nz2, 5)
        self.assertEqual(s1, s2)
        self.assertAlmostEqual(p1, p2, places=12)

    def test_exact_small_sample_wilcoxon_not_hardcoded_one(self):
        _, p_four, nz = exact_integer_wilcoxon([0.1, 0.2, 0.3, 0.4])
        self.assertEqual(nz, 4)
        self.assertAlmostEqual(p_four, 0.125, places=6)
        p_perm = paired_sign_flip_permutation_p([0.1, 0.2, 0.3, 0.4])
        self.assertAlmostEqual(p_perm, 0.125, places=6)

    def test_holm_and_bh_multiplicity_adjustments(self):
        raw = [0.001, 0.02, 0.04, 0.50]
        holm, bh = adjust_pvalues(raw)
        self.assertAlmostEqual(holm[0], 0.004, places=6)
        self.assertAlmostEqual(holm[1], 0.06, places=6)
        self.assertAlmostEqual(holm[2], 0.08, places=6)
        self.assertAlmostEqual(holm[3], 0.50, places=6)
        self.assertAlmostEqual(bh[0], 0.004, places=6)
        self.assertAlmostEqual(bh[1], 0.04, places=6)
        self.assertAlmostEqual(bh[2], 0.053333, places=5)
        self.assertAlmostEqual(bh[3], 0.50, places=6)

    def test_glm_effect_and_reference_codings_and_rung_x_family_wald(self):
        records = []
        for b in range(12):
            for rung in ("L2_lookup_8row", "L3_correct_16row"):
                for cond in ("A", "B", "C", "D"):
                    for f_idx, fam in enumerate(MODEL_FAMILIES):
                        for m_idx in range(2):
                            is_err = (
                                (cond in ("C", "D") and (b + m_idx) % 2 == 0)
                                or (rung == "L3_correct_16row" and f_idx == 2 and b % 3 == 0)
                            )
                            records.append({
                                "group": f"g-{b:02d}",
                                "rung": rung,
                                "condition": cond,
                                "model_family": fam,
                                "label": "misattributed" if is_err else "correct",
                            })
        eff = fit_cluster_robust_logistic_glm(records, active_rungs_only=True, coding="effect")
        ref = fit_cluster_robust_logistic_glm(records, active_rungs_only=True, coding="reference")
        rxf = fit_cluster_robust_logistic_glm(
            records, active_rungs_only=True, coding="effect", include_rung_x_family=True
        )
        self.assertTrue(eff["converged"])
        self.assertTrue(ref["converged"])
        self.assertEqual(eff["cluster_df"], 11)
        self.assertEqual(eff["reference_family"], MODEL_FAMILIES[0])
        eff_inter = next(c for c in eff["coefficients"] if c["parameter"] == "near_x_id_interaction")["beta"]
        ref_inter = next(c for c in ref["coefficients"] if c["parameter"] == "near_x_id_interaction")["beta"]
        self.assertAlmostEqual(eff_inter, ref_inter, places=3)
        self.assertIsNotNone(rxf["wald_rung_x_family"])
        self.assertEqual(rxf["wald_rung_x_family"]["df1"], 3)
        self.assertEqual(rxf["wald_rung_x_family"]["df2"], 11)

    def test_exact_lcm_rational_cancellation_for_24ths(self):
        diffs = [1.0 / 24.0, 1.0 / 24.0, -2.0 / 24.0, 0.0]
        p_perm = paired_sign_flip_permutation_p(diffs)
        self.assertAlmostEqual(p_perm, 1.0, places=6)

    def test_glm_any_error_dataset_fe_and_row_pos_options(self):
        records = []
        datasets = ("SciFact", "NFCorpus", "ArguAna", "FiQA", "SCIDOCS", "Quora")
        for b in range(12):
            for rung in ("L2_lookup_8row", "L3_correct_16row"):
                for cond in ("A", "B", "C", "D"):
                    for fam in MODEL_FAMILIES:
                        is_err = (cond in ("B", "D")) and ((b + (1 if rung == "L3_correct_16row" else 0)) % 2 == 0)
                        records.append({
                            "group": f"g-{b:02d}",
                            "dataset": datasets[b % 6],
                            "rung": rung,
                            "condition": cond,
                            "model_family": fam,
                            "label": "ambiguous" if is_err else "correct",
                            "target_row_pos_norm": 0.25 if cond in ("A", "B") else 0.75,
                        })
        g_err = fit_cluster_robust_logistic_glm(records, active_rungs_only=True, coding="effect", outcome_key="any_error")
        g_fe = fit_cluster_robust_logistic_glm(
            records, active_rungs_only=True, coding="effect", outcome_key="any_error", include_dataset_fe=True, include_target_row_pos=True
        )
        self.assertTrue(g_err["converged"])
        self.assertTrue(g_fe["converged"])
        self.assertEqual(g_err["outcome"], "any_error")
        self.assertTrue(any(c["parameter"] == "target_row_pos_norm" for c in g_fe["coefficients"]))
        self.assertTrue(any(c["parameter"].startswith("dataset_") for c in g_fe["coefficients"]))

    def test_detailed_contrasts_bootstrap_and_wilson_newcombe(self):
        block_rates = {}
        block_ds = {}
        datasets = ("SciFact", "NFCorpus", "ArguAna", "FiQA", "SCIDOCS", "Quora")
        flags = {c: [] for c in ("A", "B", "C", "D")}
        for b in range(18):
            g = f"g-{b:02d}"
            block_ds[g] = datasets[b % 6]
            a_val = 0.25 if b % 2 == 0 else 0.50
            b_val = 0.25 if b % 3 == 0 else 0.50
            c_val = 0.125 if b % 2 == 0 else 0.25
            d_val = c_val
            block_rates[g] = {"A": a_val, "B": b_val, "C": c_val, "D": d_val}
            for cond, val in block_rates[g].items():
                ones = int(round(val * 8))
                flags[cond].extend([1] * ones + [0] * (8 - ones))
        out = compute_detailed_contrasts(block_rates, block_ds, flags, seed=42)
        self.assertEqual(len(out), 4)
        ca = next(x for x in out if x["contrast"] == "C - A")
        self.assertLess(ca["estimate_pp"], 0.0)
        self.assertGreater(ca["design_effect"], 0.0)
        self.assertLess(ca["bootstrap95_pp"][0], ca["bootstrap95_pp"][1])
        self.assertLess(ca["cluster_t95_pp"][0], ca["cluster_t95_pp"][1])
        wn = wilson_newcombe_paired_ci(flags["C"], flags["A"])
        self.assertLess(wn[0], wn[1])


if __name__ == "__main__":
    unittest.main()
