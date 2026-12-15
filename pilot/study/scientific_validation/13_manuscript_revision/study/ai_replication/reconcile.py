"""Reconcile two blind rating sheets against the released probability sample."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys

from sklearn.metrics import cohen_kappa_score

HERE = Path(__file__).resolve().parent
PACKET = HERE.parent / "evidence/human_audit_packet"
sys.path.insert(0, str(PACKET))
from reconcile_human_gold import compute_stratified_ht_ratio

FIELDS = ("target_scope_and_scores_ok", "qualitative_direction_ok", "derived_or_extra_numbers_ok",
          "factual_full_passage_valid", "strict_target_only_valid")


def read_records(raw, required):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    header = reader.fieldnames or []
    if len(set(header)) != len(header) or set(required) - set(header):
        raise ValueError("Missing or duplicate CSV columns")
    rows = {}
    for row in reader:
        key = row["blind_id"]
        if not key or key in rows or None in row or None in row.values():
            raise ValueError(f"Missing, duplicate or malformed record: {key}")
        rows[key] = row
    return rows


def check_labels(row):
    if any(row[f] not in {"0", "1"} for f in FIELDS):
        raise ValueError(f"Expected five binary grades for {row['blind_id']}")
    expected = str(int(all(row[f] == "1" for f in FIELDS[:3])))
    if row[FIELDS[3]] != expected or row[FIELDS[4]] > expected:
        raise ValueError(f"Inconsistent factual or strict label for {row['blind_id']}")


def check_sheet(raw, template, ids):
    source = read_records(template.read_bytes(), ["blind_id", "revised_passage", *FIELDS])
    returned = read_records(raw, source[next(iter(source))].keys())
    if set(returned) != ids or set(source) != ids:
        raise ValueError("Sheet IDs differ from the sampling manifest")
    for key, row in returned.items():
        for col, value in source[key].items():
            if col not in (*FIELDS, "notes") and row[col].splitlines() != value.splitlines():
                raise ValueError(f"Changed item {key}, column {col}")
        check_labels(row)
    return returned


def agreement(a, b):
    ids = sorted(a)
    disagreements = {i: [f for f in FIELDS if a[i][f] != b[i][f]] for i in ids}
    fields = {}
    for f in FIELDS:
        x = [a[i][f] for i in ids]
        y = [b[i][f] for i in ids]
        equal = sum(i == j for i, j in zip(x, y))
        fields[f] = {"agree": equal, "n": len(ids), "agreement_pct": round(100 * equal / len(ids), 2),
                     "cohen_kappa": round(float(cohen_kappa_score(x, y)), 4) if len(set(x + y)) > 1 else None}
    return fields, {i: d for i, d in disagreements.items() if d}


def zero_count_upper(units):
    # For fixed total events, their least-detectable allocation maximizes the
    # product of stratum-specific hypergeometric zero-event probabilities.
    cells = {}
    for unit in units:
        cell = unit["cell_id"]
        N, n = cells.get(cell, (int(unit["population_N_c"]), 0))
        cells[cell] = (N, n + 1)
    steps = []
    for N, n in cells.values():
        steps.extend((N - n - k) / (N - k) for k in range(N - n))
    probability = 1.0
    for count, factor in enumerate(sorted(steps, reverse=True), 1):
        probability *= factor
        if probability < 0.025:
            return count - 1
    return len(steps)


def rate(units, denominator, numerator, upper):
    n, k = sum(denominator.values()), sum(numerator.values())
    result = {"sample_numerator": k, "sample_denominator": n, "rate_pct": None, "ci95_pct": None,
              "interval_method": "undefined (empty denominator)"}
    if n:
        ratio = compute_stratified_ht_ratio(units, numerator, denominator)
        result.update(rate_pct=ratio["rate_pct"], ci95_pct=ratio["ci95_pct"],
                      interval_method="stratified HT ratio, linearized t interval with FPC")
        if k == 0 or k == n:
            # Observed eligible units are a deterministic lower bound on the population denominator.
            limit = min(100.0, math.ceil(10000 * upper / n) / 100)
            result.update(ci95_pct=[0, limit] if k == 0 else [round(100 - limit, 2), 100],
                          interval_method="conservative finite-population hypergeometric tail, 0.025 per side")
    return result


def summarize_gate(units, gold, decisions, upper):
    if set(gold) != set(decisions) or any(type(v) not in (int, bool) or v not in (0, 1) for v in decisions.values()):
        raise ValueError("Verifier map must have a binary decision for every sampled ID")
    flawed = {i: int(not valid) for i, valid in gold.items()}
    fa = {i: int(flawed[i] and decisions[i]) for i in gold}
    fr = {i: int(gold[i] and not decisions[i]) for i in gold}
    return {"far": rate(units, flawed, fa, upper), "frr": rate(units, gold, fr, upper)}


def load_and_compare(a1, a2, manifest, cohort, expected):
    raw = [p.read_bytes() for p in (a1, a2)]
    hashes = {p.name: hashlib.sha256(content).hexdigest() for p, content in zip((a1, a2), raw)}
    if a1.resolve() == a2.resolve() or len(hashes) != 2 or hashes != expected:
        raise ValueError("The two files must match their pre-comparison SHA-256 receipt")
    m = json.loads(manifest.read_bytes())
    m = m["cohorts"][cohort] if "cohorts" in m else m
    units = m["sampled_units"]
    ids = {u["blind_id"] for u in units}
    if not ids or len(ids) != len(units):
        raise ValueError("Missing or duplicate sampling units")
    prefix = "" if cohort == "study3" else cohort + "_"
    a, b = [check_sheet(r, manifest.parent / f"{prefix}annotator_{i}_sheet.csv", ids) for i, r in enumerate(raw, 1)]
    fields, disagreements = agreement(a, b)
    return m, a, hashes, fields, disagreements


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a1", type=Path, required=True)
    ap.add_argument("--a2", type=Path, required=True)
    ap.add_argument("--sheet-hashes", type=Path, required=True, help="JSON object mapping each returned basename to SHA-256")
    ap.add_argument("--provenance", choices=("independent_blind_dual_ai_replication", "independent_blind_dual_human_replication"), required=True)
    ap.add_argument("--cohort", choices=("study1", "study2c", "study3"), default="study3")
    ap.add_argument("--manifest", type=Path, default=PACKET / "sampling_manifest_blind.json")
    ap.add_argument("--agreement-only", action="store_true")
    ap.add_argument("--adjudicated", type=Path)
    ap.add_argument("--verifier-decisions", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    inputs = [args.a1, args.a2, args.sheet_hashes, args.manifest, args.verifier_decisions, args.adjudicated]
    if args.out.resolve() in {p.resolve() for p in inputs if p}:
        raise ValueError("Choose an output file separate from input files")
    expected = json.loads(args.sheet_hashes.read_bytes())
    m, a, hashes, fields, disputes = load_and_compare(args.a1, args.a2, args.manifest, args.cohort, expected)
    result = {"provenance": args.provenance, "sheet_sha256": hashes, "cohort": args.cohort, "n_sampled": len(a),
              "population_N": m["target_population_N"], "agreement_before_adjudication": fields, "disagreements": disputes}
    if not args.agreement_only:
        if not args.verifier_decisions:
            raise ValueError("Provide --verifier-decisions for the final comparison")
        adj = read_records(args.adjudicated.read_bytes(), ["blind_id", *FIELDS, "reason"]) if args.adjudicated else {}
        if set(adj) != set(disputes):
            raise ValueError("Supply one adjudicated record per disputed passage")
        for blind_id, row in adj.items():
            check_labels(row)
            if not row["reason"].strip():
                raise ValueError(f"Missing adjudication rationale for {row['blind_id']}")
            if any(row[f] != a[blind_id][f] for f in FIELDS if f not in disputes[blind_id]):
                raise ValueError(f"Adjudication changes an agreed grade for {blind_id}")
        result["adjudication_sha256"] = hashlib.sha256(args.adjudicated.read_bytes()).hexdigest() if args.adjudicated else None
        result["verifier_decisions_sha256"] = hashlib.sha256(args.verifier_decisions.read_bytes()).hexdigest()
        decisions = json.loads(args.verifier_decisions.read_bytes())
        if not decisions:
            raise ValueError("Missing verifier decisions")
        truths = {field: {i: int(adj.get(i, row)[field]) for i, row in a.items()} for field in FIELDS[-2:]}
        upper = zero_count_upper(m["sampled_units"])
        result["labels"] = truths
        result["verifiers"] = {name: {f: summarize_gate(m["sampled_units"], gold, gate, upper)
                                      for f, gold in truths.items()} for name, gate in decisions.items()}
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(a)} items, {len(disputes)} disagreements; wrote {args.out.name}")


if __name__ == "__main__":
    main()
