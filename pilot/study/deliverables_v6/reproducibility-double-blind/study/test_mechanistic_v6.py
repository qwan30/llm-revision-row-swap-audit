"""Verification tests for the v6.1 post-hoc mechanistic audit (M1-M4)."""
from __future__ import annotations

from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest

from package_release import DEFAULT_FORBIDDEN_IDENTITY_SHA256
from verify_release import HOST_PII_PATTERNS, extract_identity_candidate_hashes

STUDY = Path(__file__).resolve().parent
AUDIT_SCRIPT = STUDY / "tmlr_upgrade/mechanistic_v6/mechanistic_audit_v6.py"
RESULTS_PATH = STUDY / "tmlr_upgrade/mechanistic_v6/mechanistic_results_v6.json"
SELF_PATH = Path(__file__).resolve()


def _load_audit_module():
    spec = importlib.util.spec_from_file_location("mechanistic_audit_v6_mod", AUDIT_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class MechanisticAuditV6Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_audit_module()
        cls.raw_bytes = RESULTS_PATH.read_bytes()
        cls.data = json.loads(cls.raw_bytes.decode("utf-8"))

    def test_deterministic_replay_and_check_flag(self) -> None:
        self.assertNotIn(b"\r\n", self.raw_bytes)
        self.assertTrue(self.raw_bytes.endswith(b"\n"))

        recomputed_a = self.mod.serialize(self.mod.build(STUDY))
        recomputed_b = self.mod.serialize(self.mod.build(STUDY))
        self.assertEqual(recomputed_a, recomputed_b)
        self.assertEqual(self.raw_bytes, recomputed_a)

        proc = subprocess.run(
            [sys.executable, str(AUDIT_SCRIPT), "--check"],
            cwd=STUDY,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        self.assertIn("PASS mechanistic_results_v6.json", proc.stdout)

    def test_input_sha256_bindings_are_complete_and_relative(self) -> None:
        bindings = self.data["input_sha256"]
        self.assertGreaterEqual(len(bindings), 16)
        self.assertIn("tmlr_upgrade/mechanistic_v6/mechanistic_audit_v6.py", bindings)
        for rel, expected_sha in bindings.items():
            self.assertNotIn("\\", rel)
            self.assertFalse(Path(rel).is_absolute(), msg=f"Non-relative binding: {rel}")
            path = STUDY / rel
            self.assertTrue(path.is_file(), msg=f"Missing bound input: {rel}")
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(actual, expected_sha, msg=f"SHA-256 mismatch for {rel}")

    def test_m1_scigen_collateral_order_and_lomo(self) -> None:
        self.assertEqual(self.data["analysis_status"], "exploratory_post_hoc")
        m1 = self.data["m1_scigen_collateral_and_order"]
        self.assertEqual(m1["analysis_status"], "exploratory_post_hoc")
        self.assertEqual(m1["blocks_total"], 30)
        self.assertEqual(m1["blocks_with_bg"], 23)
        self.assertEqual(m1["bg_occurrences_per_model"], 64)
        self.assertEqual(m1["bg_occurrences_q4_pool"], 256)

        arms = m1["arms"]
        self.assertEqual((arms["mask_then_revise"]["bg_kept_count"], arms["mask_then_revise"]["bg_total_count"]), (248, 256))
        self.assertAlmostEqual(arms["mask_then_revise"]["bg_kept_pct"], 96.875, places=10)
        self.assertEqual((arms["regenerate_from_table"]["bg_kept_count"], arms["regenerate_from_table"]["bg_total_count"]), (52, 256))
        self.assertAlmostEqual(arms["regenerate_from_table"]["bg_kept_pct"], 20.3125, places=10)
        self.assertEqual((arms["direct_stale"]["bg_kept_count"], arms["direct_stale"]["bg_total_count"]), (230, 256))
        self.assertAlmostEqual(arms["direct_stale"]["bg_kept_pct"], 89.84375, places=10)

        self.assertEqual(arms["mask_then_revise"]["both_recovered_count"], 103)
        self.assertEqual(arms["mask_then_revise"]["both_ordered_count"], 103)
        self.assertEqual(arms["mask_then_revise"]["order_reversals_count"], 0)
        self.assertEqual(arms["mask_then_revise"]["clean_and_ordered_count"], 101)

        self.assertEqual(arms["regenerate_from_table"]["both_recovered_count"], 106)
        self.assertEqual(arms["regenerate_from_table"]["both_ordered_count"], 102)
        self.assertEqual(arms["regenerate_from_table"]["order_reversals_count"], 4)
        self.assertEqual(arms["regenerate_from_table"]["clean_and_ordered_count"], 102)

        self.assertEqual(arms["direct_stale"]["both_recovered_count"], 88)
        self.assertEqual(arms["direct_stale"]["both_ordered_count"], 88)
        self.assertEqual(arms["direct_stale"]["order_reversals_count"], 0)
        self.assertEqual(arms["direct_stale"]["clean_and_ordered_count"], 82)

        q8 = m1["phi4_mini_q8"]["arms"]
        self.assertEqual((q8["direct_stale"]["bg_kept_count"], q8["direct_stale"]["bg_total_count"]), (60, 64))
        self.assertEqual((q8["mask_then_revise"]["bg_kept_count"], q8["mask_then_revise"]["bg_total_count"]), (60, 64))
        self.assertEqual(q8["mask_then_revise"]["order_reversals_count"], 0)

        c_regen = m1["bg_contrasts_q4"]["mask_vs_regen"]
        self.assertEqual(c_regen["n_blocks_with_bg"], 23)
        self.assertAlmostEqual(c_regen["full_pool_ratio"]["difference_pp"], 76.5625, places=10)
        self.assertLess(c_regen["exact_block_signflip_p"], 1e-5)

        c_direct = m1["bg_contrasts_q4"]["mask_vs_direct"]
        self.assertEqual(c_direct["n_blocks_with_bg"], 23)
        self.assertAlmostEqual(c_direct["full_pool_ratio"]["difference_pp"], 7.03125, places=10)
        self.assertAlmostEqual(c_direct["exact_block_signflip_p"], 0.015625, places=10)

        lomo_md = m1["leave_one_model_out"]["mask_vs_direct"]
        self.assertAlmostEqual(lomo_md["stale_retained_pp"]["mistral_only"], -36.666666666666664, places=9)
        self.assertAlmostEqual(lomo_md["stale_retained_pp"]["excl_mistral_3_q4"], -13.88888888888889, places=9)
        self.assertAlmostEqual(lomo_md["bg_kept_pooled_pp"]["excl_mistral_3_q4"], 9.375, places=10)

    def test_m2_table_span_mask_boundary(self) -> None:
        m2 = self.data["m2_scigen_table_span_mask_boundary"]
        self.assertEqual(m2["analysis_status"], "exploratory_post_hoc")
        self.assertEqual((m2["planted_stale_caught"], m2["planted_stale_total"]), (60, 60))
        self.assertAlmostEqual(m2["planted_stale_caught_pct"], 100.0, places=10)
        self.assertEqual(m2["blocks_all_stale_caught"], 30)
        self.assertEqual((m2["legitimate_bg_false_masked"], m2["legitimate_bg_total"]), (22, 64))
        self.assertAlmostEqual(m2["legitimate_bg_false_masked_pct"], 34.375, places=10)
        self.assertEqual(m2["blocks_with_false_masked_bg"], 9)
        self.assertEqual(len(m2["by_block"]), 30)

    def test_m3_study3c_overwrite_vs_spillover_and_subforums(self) -> None:
        m3 = self.data["m3_study3c_overwrite_vs_spillover"]
        self.assertEqual(m3["analysis_status"], "exploratory_post_hoc")
        self.assertTrue(m3["study3c_result_matched"])

        eps = m3["endpoints"]
        self.assertEqual(eps["primary_target_slot_stale"]["counts"], {"present": 70, "absent": 33})
        self.assertAlmostEqual(eps["primary_target_slot_stale"]["difference_pp"], 15.416666666666666, places=9)
        self.assertEqual(eps["secondary_exact_stale_anywhere"]["counts"], {"present": 94, "absent": 36})
        self.assertAlmostEqual(eps["secondary_exact_stale_anywhere"]["difference_pp"], 24.166666666666668, places=9)

        spill = eps["diagnostic_other_panel_stale_slots"]
        self.assertEqual(spill["counts"], {"present": 22, "absent": 0})
        self.assertAlmostEqual(spill["difference_pp"], 9.166666666666666, places=9)
        self.assertEqual(
            {m: spill["per_model"][m]["present_count"] for m in ("llama3.1-8b", "mistral-7b", "phi4-mini", "qwen2.5-7b")},
            {"llama3.1-8b": 10, "mistral-7b": 8, "phi4-mini": 0, "qwen2.5-7b": 4},
        )
        self.assertEqual(
            {m: spill["per_model"][m]["absent_count"] for m in ("llama3.1-8b", "mistral-7b", "phi4-mini", "qwen2.5-7b")},
            {"llama3.1-8b": 0, "mistral-7b": 0, "phi4-mini": 0, "qwen2.5-7b": 0},
        )

        sub = m3["subforum_stratification"]
        self.assertEqual(sub["english"]["blocks"], 15)
        self.assertEqual(sub["gaming"]["blocks"], 15)
        self.assertEqual(sub["english"]["primary_target_slot_stale"]["counts"], {"present": 38, "absent": 14})
        self.assertEqual(sub["gaming"]["primary_target_slot_stale"]["counts"], {"present": 32, "absent": 19})
        self.assertEqual(sub["english"]["diagnostic_other_panel_stale_slots"]["counts"], {"present": 12, "absent": 0})
        self.assertEqual(sub["gaming"]["diagnostic_other_panel_stale_slots"]["counts"], {"present": 10, "absent": 0})

    def test_m4_phi4_quantization_corroboration_specificity(self) -> None:
        m4 = self.data["m4_phi4_quantization_corroboration_specificity"]
        self.assertEqual(m4["analysis_status"], "exploratory_post_hoc")

        s3c = m4["study3c"]
        self.assertEqual((s3c["absent_arm"]["q4_k_m_count"], s3c["absent_arm"]["q8_0_count"]), (14, 1))
        self.assertAlmostEqual(s3c["absent_arm"]["q8_minus_q4_pp"], -21.666666666666668, places=9)
        self.assertAlmostEqual(s3c["absent_arm"]["exact_signflip_p"], 0.0078125, places=12)

        self.assertEqual((s3c["present_arm"]["q4_k_m_count"], s3c["present_arm"]["q8_0_count"]), (26, 18))
        self.assertAlmostEqual(s3c["present_arm"]["q4_k_m_pct"], 43.333333333333336, places=9)
        self.assertAlmostEqual(s3c["present_arm"]["q8_0_pct"], 30.0, places=9)

        corr = s3c["pure_table_corroboration_contrast"]
        self.assertAlmostEqual(corr["q4_k_m"]["difference_pp"], 20.0, places=9)
        self.assertAlmostEqual(corr["q8_0"]["difference_pp"], 28.333333333333332, places=9)
        self.assertAlmostEqual(corr["q8_0"]["exact_signflip_p"], 0.001953125, places=12)

        w1 = m4["wave1"]["target_error"]
        self.assertAlmostEqual(w1["q4_k_m"]["difference_pp"], 45.0, places=9)
        self.assertAlmostEqual(w1["q8_0"]["difference_pp"], 20.0, places=9)
        self.assertAlmostEqual(w1["contrast_shift_q8_minus_q4_pp"], -25.0, places=9)

    def test_exact_signflip_helpers(self) -> None:
        self.assertAlmostEqual(self.mod.exact_signflip_p_ints([1, 1, 1, 1]), 2 / 16, places=12)
        self.assertAlmostEqual(
            self.mod.exact_signflip_p_fractions([Fraction(1, 2), Fraction(1, 3), Fraction(1, 6)]),
            2 / 8,
            places=12,
        )

    def test_zero_host_pii_and_author_identity(self) -> None:
        forbidden = set(DEFAULT_FORBIDDEN_IDENTITY_SHA256)
        for path in (AUDIT_SCRIPT, RESULTS_PATH, SELF_PATH):
            text = path.read_text(encoding="utf-8")
            for pattern in HOST_PII_PATTERNS:
                self.assertIsNone(pattern.search(text), msg=f"Host PII pattern matched in {path.name}")
            hits = extract_identity_candidate_hashes(text) & forbidden
            self.assertEqual(hits, set(), msg=f"Forbidden identity hash matched in {path.name}")


if __name__ == "__main__":
    unittest.main()
