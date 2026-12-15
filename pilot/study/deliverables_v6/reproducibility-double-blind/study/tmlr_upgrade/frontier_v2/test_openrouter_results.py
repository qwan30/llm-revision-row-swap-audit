import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from openrouter_results import index_batch_rows, availability_bounds, check_products, table_text


class HostedResultsTests(unittest.TestCase):
    def test_table_reports_coverage_and_distinguishes_unavailable_effects_from_zero(self):
        def model(returned, contrasts):
            return {"returned": returned, "contrasts": contrasts,
                    "quality": {"missing_ids": ["a", "b", "c"][returned:],
                                "finish_reasons": {"stop": returned}, "empty_output_ids": []}}

        report = {"models": {
            "vendor/full": model(3, {key: {"difference_pp": value} for key, value in
                                     [("wave1", 0.), ("study3c", -5.), ("scigen", 10.)]}),
            "vendor/partial": model(1, {}),
            "vendor/absent": model(0, {}),
        }}
        table = table_text(report)
        self.assertIn("full & 3/3 & +0.00 & -5.00 & +10.00 & 0 & 0", table)
        self.assertIn("partial & 1/3 & -- & -- & -- & 0 & 0", table)
        self.assertIn("absent & 0/3 & -- & -- & -- & -- & --", table)

    def test_edited_report_or_table_fails_packaging_preflight(self):
        with TemporaryDirectory() as dirname:
            result, table = Path(dirname)/"results.json", Path(dirname)/"table.tex"
            report = {"returned_responses": 212}
            result.write_text(json.dumps(report), encoding="utf8")
            table.write_text("correct", encoding="utf8")
            check_products(report, "correct", result, table)
            result.write_text('{"returned_responses":9999}', encoding="utf8")
            with self.assertRaisesRegex(ValueError, "results.json"):
                check_products(report, "correct", result, table)
            result.write_text(json.dumps(report), encoding="utf8")
            table.write_text("invented", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "table.tex"):
                check_products(report, "correct", result, table)
    def test_unordered_provider_rows_map_by_custom_id(self):
        jobs = [{"id": "first"}, {"id": "second"}]
        rows = [{"custom_id": "job-001"}, {"custom_id": "job-000"}]
        self.assertEqual({"first": rows[1], "second": rows[0]}, index_batch_rows(rows, jobs))
        with self.assertRaises(ValueError):
            index_batch_rows([rows[0], rows[0]], jobs)

    def test_blank_arm_has_unknown_stale_rate(self):
        self.assertEqual((-100, 0), availability_bounds([None, 0], [2, None]))
        self.assertEqual((50, 50), availability_bounds([2, 1], [1, 0]))
