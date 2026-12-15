"""Offline CPU unit tests for the Google AI Ultra H100 3-Pillar Research & Training Suite."""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent

if str(STUDY) not in sys.path:
    sys.path.insert(0, str(STUDY))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import package_release  # noqa: E402
import verify_release  # noqa: E402

OWNED_FILES = (
    HERE / "ultra_drive_vault.py",
    HERE / "ultra_p1_h100_scaling.py",
    HERE / "ultra_p2_multiseed_bf16_lora.py",
    HERE / "ultra_p3_tabfact_lora_critic.py",
    HERE / "Colab_Ultra_H100_30TB_Master.ipynb",
    HERE / "ULTRA_H100_README.md",
    HERE / "test_ultra_h100.py",
)

PILLAR_SCRIPTS = (
    HERE / "ultra_p1_h100_scaling.py",
    HERE / "ultra_p2_multiseed_bf16_lora.py",
    HERE / "ultra_p3_tabfact_lora_critic.py",
)

SECRET_RE = re.compile(
    rb"(?:sk-or-v1-[0-9a-f]{64}|sk-proj-[\w-]{40,}|AIza[0-9A-Za-z_-]{35}|"
    rb"hf_[A-Za-z0-9]{20,}|-----BEGIN (?:RSA |EC )?PRIVATE KEY-----)"
)
WIN_DRIVE_PATH_RE = re.compile(r"(?:^|[\s\"'(=`])[A-Za-z]:[\\/][A-Za-z0-9_.-]")
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _resolve_study_dir_with_sft() -> Path:
    rel_cases = Path("tmlr_upgrade") / "colab_gpu_v6" / "scigen_sft_cases.json"
    if (STUDY / rel_cases).is_file():
        return STUDY
    env_dir = os.environ.get("ULTRA_H100_STUDY_DIR", "").strip()
    if env_dir and (Path(env_dir) / rel_cases).is_file():
        return Path(env_dir).resolve()
    proc = subprocess.run(
        ["git", "-C", str(STUDY), "worktree", "list", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        for line in proc.stdout.splitlines():
            if line.startswith("worktree "):
                wt_root = Path(line.split(" ", 1)[1].strip())
                candidate = wt_root / "pilot" / "study"
                if (candidate / rel_cases).is_file():
                    return candidate
    raise FileNotFoundError(
        "Could not locate tmlr_upgrade/colab_gpu_v6/scigen_sft_cases.json in study dir or git worktrees."
    )


class UltraH100SuiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.vault_mod = _load_module("test_ultra_drive_vault", HERE / "ultra_drive_vault.py")
        cls.p1_mod = _load_module("test_ultra_p1_scaling", HERE / "ultra_p1_h100_scaling.py")
        cls.p2_mod = _load_module("test_ultra_p2_lora", HERE / "ultra_p2_multiseed_bf16_lora.py")
        cls.p3_mod = _load_module("test_ultra_p3_critic", HERE / "ultra_p3_tabfact_lora_critic.py")
        cls.sft_study_dir = _resolve_study_dir_with_sft()

    def test_ast_all_from_pretrained_calls_pin_40hex_revision(self) -> None:
        for script_path in PILLAR_SCRIPTS:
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

        # Verify all configured model revisions across all 3 pillars are 40-hex commit SHAs
        self.assertEqual(len(self.p1_mod.MODEL_SPECS), 6)
        for key, spec in self.p1_mod.MODEL_SPECS.items():
            self.assertRegex(spec["revision"], HEX40_RE, f"P1 non-40-hex revision on {key}")
            self.assertFalse(spec["gated"], f"P1 model {key} must be ungated (gated=False)")

        self.assertEqual(set(self.p2_mod.MODEL_SPECS), {"qwen2.5-7b", "qwen2.5-14b"})
        for key, spec in self.p2_mod.MODEL_SPECS.items():
            self.assertRegex(spec["revision"], HEX40_RE, f"P2 non-40-hex revision on {key}")

        self.assertRegex(self.p3_mod.DEFAULT_REVISION, HEX40_RE)

        # Verify runtime validators reject non-40-hex revisions
        for mod in (self.p1_mod, self.p2_mod, self.p3_mod):
            with self.assertRaises(ValueError):
                mod.validate_pinned_revision("Qwen/Qwen2.5-7B-Instruct", "main")
            with self.assertRaises(ValueError):
                mod.validate_pinned_revision("Qwen/Qwen2.5-7B-Instruct", "a09a35458")

    def test_drive_vault_drive_and_headless_fallback_and_bundling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_drive_mydrive = root / "drive" / "MyDrive"
            fake_drive_mydrive.mkdir(parents=True)
            fake_fallback = root / "content" / "ultra_vault"
            fake_fallback.parent.mkdir(parents=True)

            # 1. Mounted Drive tier
            drive_info = self.vault_mod.configure_vault(
                create_dirs=True,
                apply_env=False,
                drive_mount=fake_drive_mydrive,
                colab_fallback=fake_fallback,
            )
            self.assertEqual(drive_info["storage_tier"], "drive_30tb")
            self.assertTrue(drive_info["drive_mounted"])
            self.assertTrue(Path(drive_info["vault_root"]).name == "research_paper_ultra_30tb")
            for sub in ("hf_cache", "checkpoints", "mlflow_db", "p1_scaling", "p2_lora", "p3_critic", "bundles"):
                self.assertTrue(Path(drive_info["dirs"][sub]).is_dir(), f"Missing vault dir {sub}")
            self.assertEqual(drive_info["env"]["HF_HOME"], drive_info["dirs"]["hf_cache"])
            self.assertEqual(drive_info["env"]["TRANSFORMERS_CACHE"], drive_info["dirs"]["hf_cache"])
            self.assertTrue(drive_info["env"]["MLFLOW_TRACKING_URI"].startswith("sqlite:///"))
            self.assertTrue(drive_info["env"]["MLFLOW_TRACKING_URI"].endswith("/mlflow_db/mlflow.db"))

            # 2. Headless fallback when Drive is not mounted
            missing_drive = root / "unmounted_drive" / "MyDrive"
            headless_info = self.vault_mod.configure_vault(
                create_dirs=True,
                apply_env=False,
                drive_mount=missing_drive,
                colab_fallback=fake_fallback,
            )
            self.assertEqual(headless_info["storage_tier"], "colab_local_fallback")
            self.assertFalse(headless_info["drive_mounted"])
            self.assertEqual(Path(headless_info["vault_root"]), fake_fallback)

            # 3. Output bundler includes JSON receipts and excludes weight binaries
            p1_out = Path(headless_info["dirs"]["p1_scaling"])
            (p1_out / "sample_receipt.json").write_text('{"ok": true}\n', encoding="utf8")
            (p1_out / "ignored_weights.safetensors").write_bytes(b"weights")
            bundle = self.vault_mod.package_vault_outputs(headless_info["vault_root"])
            self.assertEqual(bundle["n_files"], 1)
            with zipfile.ZipFile(bundle["bundle_path"], "r") as zf:
                names = set(zf.namelist())
                self.assertIn("outputs/p1_scaling/sample_receipt.json", names)
                self.assertIn("outputs_sha256_manifest.json", names)
                self.assertNotIn("outputs/p1_scaling/ignored_weights.safetensors", names)

    def test_pillar_dry_runs_all_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_vault:
            # Pillar 1 --dry-run
            p1_proc = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "ultra_p1_h100_scaling.py"),
                    "--dry-run",
                    "--study-dir",
                    str(STUDY),
                    "--vault-root",
                    tmp_vault,
                ],
                cwd=STUDY,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p1_proc.returncode, 0, msg=f"P1 dry-run failed:\n{p1_proc.stderr}")
            p1_payload = json.loads(p1_proc.stdout)
            self.assertEqual(p1_payload["mode"], "dry_run")
            self.assertEqual(p1_payload["verified_prompts"], 180)
            self.assertEqual(p1_payload["decoding"]["attn_implementation"], "sdpa")
            self.assertTrue(p1_payload["budget_estimate"]["all_ungated"])
            sel_models = p1_payload["budget_estimate"]["selected_models"]
            self.assertEqual(
                set(sel_models),
                {"phi4-mini", "mistral-7b", "qwen2.5-7b", "qwen2.5-14b", "qwen2.5-32b", "qwen2.5-72b-nf4"},
            )
            self.assertEqual(sel_models["qwen2.5-14b"]["batch_size"], 8)
            self.assertEqual(sel_models["qwen2.5-32b"]["batch_size"], 4)
            self.assertEqual(sel_models["qwen2.5-72b-nf4"]["batch_size"], 4)
            self.assertEqual(sel_models["qwen2.5-72b-nf4"]["quantization"], "nf4")

            # Pillar 2 --dry-run (points --study-dir at the study checkout containing scigen_sft_cases.json)
            p2_proc = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "ultra_p2_multiseed_bf16_lora.py"),
                    "--dry-run",
                    "--study-dir",
                    str(self.sft_study_dir),
                    "--vault-root",
                    tmp_vault,
                ],
                cwd=STUDY,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p2_proc.returncode, 0, msg=f"P2 dry-run failed:\n{p2_proc.stderr}")
            p2_payload = json.loads(p2_proc.stdout)
            self.assertEqual(p2_payload["mode"], "dry_run")
            self.assertEqual(p2_payload["seeds"], [101, 202, 303])
            self.assertEqual(set(p2_payload["models"]), {"qwen2.5-7b", "qwen2.5-14b"})
            self.assertEqual(p2_payload["lora_config"]["r"], 32)
            self.assertEqual(p2_payload["lora_config"]["lora_alpha"], 64)
            self.assertEqual(len(p2_payload["lora_config"]["target_modules"]), 7)
            self.assertEqual(
                p2_payload["split_counts"],
                {"train_dev": 112, "calibration_val": 20, "sealed_heldout": 44},
            )
            self.assertIn("PASS lineage", p2_payload["lineage_gate"])

            # Pillar 3 --dry-run
            p3_proc = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "ultra_p3_tabfact_lora_critic.py"),
                    "--dry-run",
                    "--study-dir",
                    str(STUDY),
                    "--vault-root",
                    tmp_vault,
                ],
                cwd=STUDY,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p3_proc.returncode, 0, msg=f"P3 dry-run failed:\n{p3_proc.stderr}")
            p3_payload = json.loads(p3_proc.stdout)
            self.assertEqual(p3_payload["mode"], "dry_run")
            self.assertEqual(p3_payload["seeds"], [101, 202, 303])
            self.assertEqual(p3_payload["tabfact200_verification"]["n_tables"], 200)
            self.assertEqual(p3_payload["tabfact200_verification"]["entailed_count"], 89)
            self.assertEqual(p3_payload["tabfact200_verification"]["refuted_count"], 111)
            self.assertEqual(p3_payload["rqhu_minimal_pair_fixtures"]["total_items"], 15)
            self.assertEqual(p3_payload["rqhu_minimal_pair_fixtures"]["invalid_minimal_pairs_count"], 14)
            self.assertEqual(p3_payload["rqhu_minimal_pair_fixtures"]["v5_schema_false_acceptances_count"], 12)

    def test_tabfact200_exclusion_filter_blocks_all_200_tables(self) -> None:
        tf200_path = STUDY / "tmlr_upgrade" / "external_verifier" / "tabfact200_items.json"
        excl = self.p3_mod.build_tabfact200_exclusion_index(tf200_path)
        self.assertEqual(excl["n_tables"], 200)
        self.assertEqual(excl["positive_count"], 89)
        self.assertEqual(excl["negative_count"], 111)

        # Every single one of the 200 TabFact-200 tables must be blocked across all representation variants
        for item in excl["items"]:
            raw_tid = item["table"]
            stem = self.p3_mod.normalize_table_id(raw_tid)
            doc = item["document"]
            body = doc.split("\n", 1)[1] if "\n" in doc else doc

            for variant in (
                {"table_id": raw_tid},
                {"table_id": stem},
                {"table_id": f"data/all_csv/{stem}.html.csv"},
                {"table_id": "synthetic-unrelated-id", "csv_sha256": item["csv_sha256"]},
                {"table_id": "synthetic-unrelated-id", "table_text": body.replace(" | ", "#")},
            ):
                blocked, reason = self.p3_mod.is_excluded_tabfact_record(variant, excl)
                self.assertTrue(blocked, msg=f"Failed to block TabFact-200 table {raw_tid}: {variant}")
                self.assertIsNotNone(reason)

        # Confirm strict leakage assertion raises on leaked item and passes on disjoint item
        with self.assertRaises(ValueError):
            self.p3_mod.assert_zero_tabfact200_leakage([{"table_id": excl["items"][0]["table"]}], excl, "train")

        clean = [{"table_id": "9-99999999-99.html.csv", "table_text": "a | b\n1 | 2", "claim": "a is 1", "label": 1}]
        kept, n_excl = self.p3_mod.filter_disjoint_tabfact_records(clean, excl)
        self.assertEqual(len(kept), 1)
        self.assertEqual(n_excl, 0)
        self.p3_mod.assert_zero_tabfact200_leakage(kept, excl, "train")

    def test_master_notebook_is_valid_nbformat_v4_with_h100_metadata(self) -> None:
        nb_path = HERE / "Colab_Ultra_H100_30TB_Master.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf8"))
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertEqual(nb.get("nbformat_minor"), 5)

        meta = nb.get("metadata", {})
        self.assertEqual(meta.get("accelerator"), "GPU")
        colab_meta = meta.get("colab", {})
        self.assertEqual(colab_meta.get("gpuType"), "H100")
        self.assertEqual(colab_meta.get("machine_shape"), "hm")

        cells = nb.get("cells")
        self.assertIsInstance(cells, list)
        self.assertGreaterEqual(len(cells), 9)

        sources: list[str] = []
        for idx, cell in enumerate(cells):
            self.assertIn(cell.get("cell_type"), {"markdown", "code", "raw"}, f"Invalid cell_type at {idx}")
            src = cell.get("source")
            self.assertIsInstance(src, list, f"Cell {idx} source must be list of strings")
            sources.append("".join(src))
            if cell["cell_type"] == "code":
                self.assertIn("outputs", cell)
                self.assertIn("execution_count", cell)

        joined = "\n".join(sources)
        for marker in (
            "nvidia-smi",
            "drive.mount",
            "/content/ultra_vault",
            "/content/study_colab_input.zip",
            "ultra_drive_vault",
            "verify_freeze.py --lineage-only",
            "ultra_p1_h100_scaling.py",
            "ultra_p2_multiseed_bf16_lora.py",
            "ultra_p3_tabfact_lora_critic.py",
            "paper1_ultra_h100_outputs.zip",
            "--mlflow",
        ):
            self.assertIn(marker, joined, f"Notebook missing required workflow marker: {marker}")

    def test_zero_host_pii_identity_or_secrets_in_all_created_files(self) -> None:
        forbidden_hashes = set(package_release.DEFAULT_FORBIDDEN_IDENTITY_SHA256)
        for path in OWNED_FILES:
            self.assertTrue(path.is_file(), f"Missing owned file: {path}")
            raw = path.read_bytes()
            text = raw.decode("utf8")
            for pat in verify_release.HOST_PII_PATTERNS:
                self.assertIsNone(pat.search(text), f"Host PII pattern {pat.pattern!r} matched in {path.name}")
            self.assertFalse(verify_release.scan_text_for_host_pii(text, []), f"Host PII scan hit in {path.name}")
            self.assertIsNone(WIN_DRIVE_PATH_RE.search(text), f"Windows drive path leaked in {path.name}")
            matched_id = forbidden_hashes & verify_release.extract_identity_candidate_hashes(text)
            self.assertFalse(matched_id, f"Forbidden double-blind identity hash matched in {path.name}")
            self.assertIsNone(SECRET_RE.search(raw), f"Secret pattern matched in {path.name}")


if __name__ == "__main__":
    unittest.main()
