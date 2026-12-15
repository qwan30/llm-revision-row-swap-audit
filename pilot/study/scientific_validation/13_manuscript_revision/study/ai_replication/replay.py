"""Replay the Study 3 AI audit from returned sheets, R5 tables and recorded predictions."""

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(STUDY))
from schema_gate_v5 import TableSchema, evaluate_passage_v5, strip_ids


def load(path):
    return json.loads(path.read_bytes())


def build_decisions():
    evidence = STUDY / "evidence"
    study3 = evidence / "v5_prospective"
    key = load(evidence / "gold_v5/human_packet_unblinding_key_v5.json")["cohorts"]["study3"]
    decisions = key["precomputed_verifier_decisions_by_blind_id"]
    cases = {b["group"]: b for b in load(study3 / "cases_v5_ext.json")["blocks"]}
    generations = load(study3 / "heldout_raw_generations_v5.json")
    generations.update(load(study3 / "heldout_oot_generations_v5.json"))
    ver = STUDY / "postfreeze_verifiers"
    cache = load(ver / "decisions.json")
    source = evidence / "human_audit_packet/annotator_1_sheet.csv"
    with source.open(encoding="utf-8", newline="") as handle:
        items = {r["blind_id"]: r for r in csv.DictReader(handle)}
    if set(key["unit_map"]) != set(items):
        raise ValueError("Invalid key coverage")
    mapping = {"schema": "V5_schema", "scoped": "Scoped_MiniCheck_CalJ", "schema_scoped": "V5_schema_and_scoped",
               "bespoke": "Bespoke_MiniCheck_7B_CalJ", "schema_bespoke": "V5_schema_and_Bespoke"}
    decisions.update({name: {} for name in [*mapping.values(), "V5_schema_strict"]})
    cols = ("dataset", "split", "panel", "query_count", "method", "metric", "score")
    for blind, unit in key["unit_map"].items():
        job = unit["job_key"]
        item = items[blind]
        block = cases[unit["group"]]
        prose = strip_ids(generations[job]["revision"])
        shown = block["shown_rows_16"]
        row_lines = [" | ".join(cols), *[" | ".join(str(r[col]) for col in cols) for r in shown]]
        if item["revised_passage"] != prose or item["source_table_16rows"].splitlines() != row_lines:
            raise ValueError(f"Source mismatch for {blind}")
        gate = evaluate_passage_v5(prose, TableSchema.from_rows(shown, block["targets"]), pre_audit_locked=True)
        predictions = cache[job]
        if predictions["cohort"] != "S3" or predictions["schema"] != gate["v5_accept"]:
            raise ValueError(f"Schema replay differs for {blind}")
        for key_name, verifier in mapping.items():
            decisions[verifier][blind] = predictions[key_name]
        decisions["V5_schema_strict"][blind] = gate["v5_strict_accept"]
    return decisions


def main():
    agreement = HERE / "agreement.json"
    results = HERE / "results.json"
    decisions = HERE / "verifier-decisions.json"
    adj = HERE / "adjudication.csv"
    expected = "286d5c23fdba2f6c5bc1bb7e23e1c2c9defe0aa880df288e5e04c74c45c4d8c9"
    if hashlib.sha256(adj.read_bytes()).hexdigest() != expected:
        raise ValueError("Adjudication ledger differs from the pre-verifier record")
    args = [sys.executable, str(HERE / "reconcile.py"), "--a1", str(HERE / "rater-a.csv"),
            "--a2", str(HERE / "rater-b.csv"), "--sheet-hashes", str(HERE / "rater-sha256.json"),
            "--provenance", "independent_blind_dual_ai_replication"]
    subprocess.run([*args, "--agreement-only", "--out", str(agreement)], check=True)
    decisions.write_text(json.dumps(build_decisions(), indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    subprocess.run([*args, "--adjudicated", str(adj), "--verifier-decisions", str(decisions),
                    "--out", str(results)], check=True)
    r = load(results)
    factual = r["verifiers"]["V5_schema"]["factual_full_passage_valid"]
    strict = r["verifiers"]["V5_schema_strict"]["strict_target_only_valid"]
    labels = r["agreement_before_adjudication"]
    n = r["n_sampled"]
    def ratio(metric):
        if metric["ci95_pct"] is None:
            return f"{metric['sample_numerator']}/{metric['sample_denominator']} (undefined)"
        lo, hi = metric["ci95_pct"]
        return f"{metric['sample_numerator']}/{metric['sample_denominator']} (95\\% interval {lo:.1f}--{hi:.1f}\\%)"
    def kappa(field):
        value = labels[field]["cohen_kappa"]
        return "$\\kappa$ undefined" if value is None else f"$\\kappa={value:.2f}$"
    text = (
        f"Two Codex sessions using the same model family independently assessed the same {n} blinded Study~3 passages sampled from 12 strata. "
        f"They agreed on {labels['factual_full_passage_valid']['agree']}/{n} factual labels "
        f"({kappa('factual_full_passage_valid')}) and "
        f"{labels['strict_target_only_valid']['agree']}/{n} strict labels "
        f"({kappa('strict_target_only_valid')}). "
        f"Direction judgments agreed on {labels['qualitative_direction_ok']['agree']}/{n} "
        f"({kappa('qualitative_direction_ok')}). "
        f"An AI adjudicator resolved comparisons using the named table rows. "
        f"Against the factual labels, the base schema gate falsely accepted {ratio(factual['far'])} and "
        f"falsely rejected {ratio(factual['frr'])}. Against the strict labels, the strict gate falsely "
        f"accepted {ratio(strict['far'])} and falsely rejected {ratio(strict['frr'])}. "
        f"The sample has equal inclusion probabilities. Intervals at zero events use a conservative "
        f"finite-population bound. This supplementary assessment uses AI judgments throughout.\n"
    )
    (HERE / "summary.tex").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
