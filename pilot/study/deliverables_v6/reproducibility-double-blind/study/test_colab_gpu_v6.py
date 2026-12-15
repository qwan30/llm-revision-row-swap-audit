"""Offline CPU unit tests for the Paper 1 Colab GPU & QLoRA harness (colab_gpu_v6)."""
from __future__ import annotations

import ast
import csv
import importlib.util
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

STUDY = Path(__file__).resolve().parent
COLAB_DIR = STUDY / "tmlr_upgrade" / "colab_gpu_v6"
EXT_PROSE_DIR = STUDY / "tmlr_upgrade" / "external_prose"

if str(STUDY) not in sys.path:
    sys.path.insert(0, str(STUDY))

import package_release  # noqa: E402
import package_release_v6  # noqa: E402
import verify_release  # noqa: E402

OWNED_FILES = (
    COLAB_DIR / "scigen_sft_prepare.py",
    COLAB_DIR / "scigen_sft_lineage.tsv",
    COLAB_DIR / "scigen_sft_cases.json",
    COLAB_DIR / "colab_bf16_scale.py",
    COLAB_DIR / "colab_scigen_qlora.py",
    COLAB_DIR / "PROTOCOL_COLAB_V6.md",
    COLAB_DIR / "Colab_Paper1_A100_Runner.ipynb",
    STUDY / "test_colab_gpu_v6.py",
)

REQUIRED_HELDOUT_FIELDS = (
    "spans",
    "stale_values",
    "target_values",
    "stale_draft",
    "masked_draft",
    "human_draft",
    "rows",
    "headers",
    "target_row_index",
    "donor_row_index",
    "target_col_names",
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _norm_pid(paper_id: object) -> str:
    return re.sub(r"v\d+$", "", str(paper_id).strip()).lower()


class ColabGpuV6Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bf16_mod = _load_module("colab_bf16_scale_testmod", COLAB_DIR / "colab_bf16_scale.py")
        cls.qlora_mod = _load_module("colab_scigen_qlora_testmod", COLAB_DIR / "colab_scigen_qlora.py")
        cls.sft_cases = json.loads((COLAB_DIR / "scigen_sft_cases.json").read_text(encoding="utf8"))
        cls.ext_cases = json.loads((EXT_PROSE_DIR / "cases.json").read_text(encoding="utf8"))

    def test_zero_overlap_with_external_prose_and_split_integrity(self) -> None:
        ext_pids = {_norm_pid(c["paper_id"]) for c in self.ext_cases}
        ext_sids = {str(c["source_id"]) for c in self.ext_cases}
        sft_pids = [_norm_pid(c["paper_id"]) for c in self.sft_cases]
        sft_sids = [str(c["source_id"]) for c in self.sft_cases]

        self.assertEqual(len(sft_pids), len(set(sft_pids)), "Duplicate paper_id within scigen_sft_cases.json")
        self.assertEqual(len(sft_sids), len(set(sft_sids)), "Duplicate source_id within scigen_sft_cases.json")
        self.assertFalse(set(sft_pids) & ext_pids, "paper_id overlap with external_prose/cases.json")
        self.assertFalse(set(sft_sids) & ext_sids, "source_id overlap with external_prose/cases.json")

        by_split = {
            split: [c for c in self.sft_cases if c["split"] == split]
            for split in ("train_dev", "calibration_val", "sealed_heldout")
        }
        self.assertGreater(len(by_split["train_dev"]), 0)
        self.assertGreater(len(by_split["calibration_val"]), 0)
        self.assertGreaterEqual(len(by_split["sealed_heldout"]), 40)
        self.assertEqual(sum(len(v) for v in by_split.values()), len(self.sft_cases))

        for case in by_split["sealed_heldout"]:
            for field in REQUIRED_HELDOUT_FIELDS:
                self.assertIn(field, case, f"Missing {field} on {case.get('block')}")
            self.assertEqual(len(case["spans"]), 2)
            self.assertEqual(len(case["stale_values"]), 2)
            self.assertEqual(len(case["target_values"]), 2)
            sc_human = self.qlora_mod.score_case_revision(case, case["human_draft"])
            sc_stale = self.qlora_mod.score_case_revision(case, case["stale_draft"])
            sc_masked = self.qlora_mod.score_case_revision(case, case["masked_draft"])
            self.assertEqual(sc_human["clean_both_recovered"], 1)
            self.assertEqual(sc_stale["stale_retained"], 2)
            self.assertEqual(sc_masked["placeholder_leftover"], 1)

    def test_verify_freeze_lineage_only_passes(self) -> None:
        lineage_path = COLAB_DIR / "scigen_sft_lineage.tsv"
        proc = subprocess.run(
            [sys.executable, str(STUDY / "verify_freeze.py"), "--lineage-only", str(lineage_path)],
            cwd=STUDY,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=f"verify_freeze failed: {proc.stdout}\n{proc.stderr}")
        self.assertIn("PASS lineage", proc.stdout)

        with lineage_path.open(encoding="utf8", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            self.assertEqual(reader.fieldnames, ["split", "block_id", "source_group_id", "usage_role"])
            rows = list(reader)
        self.assertEqual(len(rows), len(self.sft_cases))
        for row, case in zip(rows, self.sft_cases):
            self.assertEqual(row["split"], case["split"])
            self.assertEqual(row["block_id"], case["block"])
            self.assertEqual(row["source_group_id"], case["paper_id"])
            self.assertEqual(row["usage_role"], "unit")

    def test_table_span_mask_masks_donor_numbers_and_preserves_non_table_numbers(self) -> None:
        synthetic = {
            "headers": ["Model", "F1", "Acc", "Latency"],
            "rows": [
                ["Baseline-A", "71.4", "68.2", "14.0"],
                ["Ours", "84.6", "81.9", "12.5"],
                ["Comparator-B", "79.3", "75.0", "16.2"],
            ],
            "target_row_index": 1,
            "donor_row_index": 0,
            "target_col_names": ["F1", "Acc"],
            "target_values": ["84.6", "81.9"],
            "stale_values": ["71.4", "68.2"],
            "spans": [[60, 64], [83, 87]],
            "human_draft": (
                "In 2024 across 5 benchmarks with latency 12.5 ms, Ours hits 84.6 F1 and achieves 81.9 Acc, "
                "beating Comparator-B at 79.3 F1 while using 99.1% fewer tokens."
            ),
            "stale_draft": (
                "In 2024 across 5 benchmarks with latency 12.5 ms, Ours hits 71.4 F1 and achieves 68.2 Acc, "
                "beating Comparator-B at 79.3 F1 while using 99.1% fewer tokens."
            ),
        }
        masked = self.qlora_mod.table_span_mask(synthetic)
        self.assertNotIn("71.4", masked)
        self.assertNotIn("68.2", masked)
        self.assertNotIn("79.3", masked)
        self.assertIn("<VAL_1>", masked)
        self.assertIn("<VAL_2>", masked)
        self.assertIn("<VAL_3>", masked)
        self.assertIn("2024", masked)
        self.assertIn("5 benchmarks", masked)
        self.assertIn("12.5 ms", masked)
        self.assertIn("99.1%", masked)

        heldout = [c for c in self.sft_cases if c["split"] == "sealed_heldout"]
        for case in heldout:
            audit = self.qlora_mod.table_span_mask_audit(case)
            self.assertEqual(audit["planted_stale_masked"], 2, f"Missed planted stale value on {case['block']}")
            self.assertGreaterEqual(audit["n_masked"], 2)

    def test_colab_notebook_is_valid_nbformat_v4(self) -> None:
        nb_path = COLAB_DIR / "Colab_Paper1_A100_Runner.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf8"))
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertIsInstance(nb.get("nbformat_minor"), int)
        self.assertIsInstance(nb.get("metadata"), dict)
        cells = nb.get("cells")
        self.assertIsInstance(cells, list)
        self.assertGreaterEqual(len(cells), 7)

        all_sources: list[str] = []
        for idx, cell in enumerate(cells):
            self.assertIn(cell.get("cell_type"), {"markdown", "code", "raw"}, f"Invalid cell_type at {idx}")
            src = cell.get("source")
            self.assertIsInstance(src, list, f"Cell {idx} source must be a list of lines")
            all_sources.append("".join(src))
            if cell["cell_type"] == "code":
                self.assertIn("outputs", cell)
                self.assertIn("execution_count", cell)

        joined = "\n".join(all_sources)
        for marker in (
            "nvidia-smi",
            "drive.mount",
            "pip install",
            "verify_freeze.py --lineage-only",
            "colab_bf16_scale.py",
            "colab_scigen_qlora.py",
            "ZipFile",
        ):
            self.assertIn(marker, joined, f"Notebook missing expected workflow marker: {marker}")

    def test_ast_all_from_pretrained_calls_pin_revision(self) -> None:
        targets = (COLAB_DIR / "colab_bf16_scale.py", COLAB_DIR / "colab_scigen_qlora.py")
        for script_path in targets:
            tree = ast.parse(script_path.read_text(encoding="utf8"), filename=str(script_path))
            calls: list[ast.Call] = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "from_pretrained":
                    calls.append(node)
            self.assertGreaterEqual(len(calls), 2, f"Expected >=2 .from_pretrained() calls in {script_path.name}")
            for call in calls:
                kw_names = {kw.arg for kw in call.keywords if kw.arg is not None}
                self.assertIn(
                    "revision",
                    kw_names,
                    f"Unpinned .from_pretrained() at {script_path.name}:{call.lineno}",
                )

        hex40 = re.compile(r"^[0-9a-f]{40}$")
        for key, spec in self.bf16_mod.MODEL_SPECS.items():
            self.assertRegex(spec["revision"], hex40, f"Non-40-hex revision on {key}")
        self.assertRegex(self.qlora_mod.DEFAULT_REVISION, hex40)

    def test_zero_host_pii_identity_or_secrets_in_owned_files(self) -> None:
        forbidden_hashes = set(package_release.DEFAULT_FORBIDDEN_IDENTITY_SHA256)
        for path in OWNED_FILES:
            self.assertTrue(path.is_file(), f"Missing owned file: {path}")
            raw = path.read_bytes()
            text = raw.decode("utf8")
            for pat in verify_release.HOST_PII_PATTERNS:
                self.assertIsNone(pat.search(text), f"Host PII pattern {pat.pattern!r} matched in {path.name}")
            self.assertFalse(verify_release.scan_text_for_host_pii(text, []), f"Host PII scan hit in {path.name}")
            matched_id = forbidden_hashes & verify_release.extract_identity_candidate_hashes(text)
            self.assertFalse(matched_id, f"Forbidden double-blind identity hash matched in {path.name}")
            self.assertIsNone(package_release_v6.SECRET.search(raw), f"Secret pattern matched in {path.name}")

    def test_offline_dry_runs_succeed(self) -> None:
        for script in (COLAB_DIR / "colab_bf16_scale.py", COLAB_DIR / "colab_scigen_qlora.py"):
            proc = subprocess.run(
                [sys.executable, str(script), "--dry-run"],
                cwd=STUDY,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=f"{script.name} --dry-run failed:\n{proc.stderr}")
            payload = json.loads(proc.stdout)
            self.assertEqual(payload.get("mode"), "dry_run")


if __name__ == "__main__":
    unittest.main()
