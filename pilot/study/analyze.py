import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import mean

from grade import LABELS, blind_id, classify, id_check, strip_ids, support_addition
from run import CONDITIONS, EVIDENCE, HERE, log_rows, parse_attempt, prompt_for, read_json, sha, write_json

CONTRASTS = {"C - A": {"C": 1, "A": -1}, "D - C": {"D": 1, "C": -1},
             "B - A": {"B": 1, "A": -1}, "(D - C) - (B - A)": {"D": 1, "C": -1, "B": -1, "A": 1}}
DATASETS = ("SciFact", "NFCorpus", "ArguAna")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def audit_cases(manifest):
    with (EVIDENCE / "query-scores.csv").open(encoding="utf-8", newline="") as stream:
        source = {(r["dataset"], r["query_id"]): r for r in csv.DictReader(stream)}
    seen = set()
    row_ids = set()
    for case in manifest["cases"]:
        dataset = case["dataset"]
        keys = {(dataset, q) for q in case["query_ids"]}
        assert len(keys) == len(case["query_ids"]) and keys.isdisjoint(seen) and keys <= source.keys()
        seen.update(keys)
        if "excluded" in case:
            continue
        rows = [*case["targets"], case["near"], case["far"]]
        assert set(case["panels"]) == {r["panel"] for r in rows}
        for row in rows:
            panel = case["panels"][row["panel"]]
            assert row["result_id"] not in row_ids
            row_ids.add(row["result_id"])
            assert len(panel) == row["query_count"] == len(keys) // 3
            assert len(set(panel)) == len(panel) and {(dataset, q) for q in panel} <= keys
            computed = mean(float(source[(dataset, q)][row["method"]]) for q in panel)
            assert f"{computed:.3f}" == row["score"]
        target, anchor, near, far = [Decimal(r["score"]) for r in rows]
        assert Decimal(".005") <= abs(near - target) <= Decimal(".030")
        assert Decimal(".080") <= abs(far - target) <= Decimal(".200")
        assert abs(far - anchor) >= Decimal(".060") and len(set([target, anchor, near, far])) == 4
        assert [float(near - target), float(far - target)] == [case["signed_gaps"][key] for key in ("near", "far")]
    assert seen == source.keys()


def read_stage(stage, cases):
    root = EVIDENCE / "runs" / stage
    run_lock = EVIDENCE / f"{stage}-lock.json"
    lock = read_json(run_lock)
    index = read_json(root / "index.json")
    assert index["lock_sha256"] == sha(run_lock)
    for name, digest in lock["hashes"].items():
        candidate = HERE / name
        if stage == "pilot" and name == "grade.py":
            candidate = EVIDENCE / "versions/pilot-grade.py"
        assert sha(candidate) == digest, (stage, name)
    runs = index["runs"]
    assert [[r["group"], r["condition"]] for r in runs] == lock["order"]
    assert len(runs) == len(set(tuple(pair) for pair in lock["order"]))
    lower = EVIDENCE / "scoring" / stage
    packet = {p["id"]: p for p in read_json(lower / "blind-packet.json")}
    prose = read_json(lower / "prose-labels.json")
    assert prose["packet_sha256"] == sha(lower / "blind-packet.json")
    assert prose["review_sha256"] == sha(lower / "review.json")
    labels = {p["id"]: p for p in prose["rows"]}
    ids = read_json(lower / "id-labels.json")
    assert ids["prose_sha256"] == sha(lower / "prose-labels.json")
    ids = {p["id"]: p for p in ids["rows"]}
    assert set(ids) == set(labels) == set(packet)
    rates = defaultdict(dict)
    claims, errors = [], []
    per_condition = {
        c: {"condition": c, "expected_runs": 0, "returned_runs": 0, "technical_missing": 0,
            "failed_attempts": 0, "claims": 0, **dict.fromkeys(LABELS, 0), "additions": 0,
            "unsupported_additions": 0, "correct_target_ids": 0, "ids_with_correct_prose": 0}
        for c in CONDITIONS
    }
    found_threads = set()
    for run in runs:
        group, condition = run["group"], run["condition"]
        counts = per_condition[condition]
        counts["expected_runs"] += 1
        case = cases[group]
        base = root / group / condition
        assert len(run["attempts"]) == len(list(base.glob("attempt-*"))) <= 2
        delivered = run["delivered_attempt"]
        if len(run["attempts"]) == 2:
            assert run["attempts"][0]["status"] == "transient"
        for i, expected in enumerate(run["attempts"], 1):
            attempt = base / f"attempt-{i}"
            actual = parse_attempt(attempt)
            assert {k: v for k, v in actual.items() if k != "revision"} == expected
            assert (attempt / "prompt.txt").read_text(encoding="utf-8") == prompt_for(case, condition)
            assert actual["argv"] == lock["flags"] and actual["cli_version"] == lock["cli_version"]
            for line in (attempt / "events.jsonl").read_text(encoding="utf-8-sig").splitlines():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    assert actual["timeout"]
                    continue
                if item["type"] == "thread.started":
                    assert item["thread_id"] not in found_threads
                    found_threads.add(item["thread_id"])
            if actual["status"] != "returned":
                counts["failed_attempts"] += 1
                errors.append({"group": group, "condition": condition, "attempt": i, "status": actual["status"]})
        assert delivered == next((i for i, a in enumerate(run["attempts"], 1) if a["status"] == "returned"), None)
        if delivered is None:
            counts["technical_missing"] += 1
            rates[group][condition] = None
            continue
        raw = parse_attempt(base / f"attempt-{delivered}")["revision"]
        assert (base / f"attempt-{delivered}/revision.txt").read_text(encoding="utf-8") == raw
        key = blind_id(stage, group, condition)
        assert ids[key]["condition"] == condition and ids[key]["group"] == group
        assert strip_ids(raw) == packet[key]["prose"]
        grade = labels[key]
        counts["returned_runs"] += 1
        shown = log_rows(case, condition)
        for target in case["targets"]:
            method = target["method"]
            claim = grade["claims"][method]
            label = grade["labels"][method]
            assert label == classify(claim, target, packet[key]["sources"])
            counts[label] += 1
            counts["claims"] += 1
            citation = ids[key]["citations"][method]
            assert citation == id_check(raw, claim, target, shown)
            counts["correct_target_ids"] += int(citation["status"] == "target_id")
            counts["ids_with_correct_prose"] += int(citation["status"] == "target_id" and label == "correct")
            claims.append({
                "stage": stage, "group": group, "dataset": case["dataset"], "condition": condition,
                "blind_id": key, "attempt": delivered, "method": method, "expected": target["score"],
                "reported": claim.get("number") if claim else None, "label": label,
                "target_result_id": target["result_id"], "cited_result_id": citation["id"],
                "id_label": citation["status"], "evidence": claim.get("excerpt") if claim else None,
            })
        counts["additions"] += len(grade["additions"])
        for add in grade["additions"]:
            assert add["supported"] == support_addition(add, packet[key]["targets"], packet[key]["sources"])
            counts["unsupported_additions"] += not add["supported"]
        rates[group][condition] = sum(label == "misattributed" for label in grade["labels"].values()) / 2

    complete = [g for g, observed in rates.items() if len(observed) == 4 and all(v is not None for v in observed.values())]
    strata = [[g for g in complete if cases[g]["dataset"] == dataset] for dataset in DATASETS]
    contrasts = []
    for name, weights in CONTRASTS.items():
        by_group = {g: sum(rates[g][c] * w for c, w in weights.items()) for g in complete}
        lower_bounds, upper_bounds = [], []
        for record in rates.values():
            known = sum(record[c] * w for c, w in weights.items() if record[c] is not None)
            lower_bounds.append(known + sum(min(w, 0) for c, w in weights.items() if record[c] is None))
            upper_bounds.append(known + sum(max(w, 0) for c, w in weights.items() if record[c] is None))
        interval = None
        if len(complete) >= 12 and all(len(s) >= 3 for s in strata) and len(set(by_group.values())) > 1:
            rng = random.Random(841371)
            sampled = sorted(mean(by_group[g] for s in strata for g in rng.choices(s, k=len(s)))
                             for _ in range(10000))
            interval = [sampled[249], sampled[9749]]
        contrasts.append({
            "contrast": name, "complete_blocks": len(complete),
            "estimate": mean(by_group.values()) if by_group else None, "bootstrap95": interval,
            "missing_worst": [mean(lower_bounds), mean(upper_bounds)],
        })
    content = {
        "phase": stage, "intended_blocks": len(rates), "complete_blocks": len(complete),
        "case_counts_by_dataset": dict(Counter(cases[g]["dataset"] for g in rates)),
        "condition_counts": list(per_condition.values()), "contrasts": contrasts,
        "independence_sensitivity_upper_if_zero": (
            1 - .05**(1 / len(complete)) if complete and all(
                rates[g][c] == 0 for g in complete for c in CONDITIONS) else None
        ),
        "technical_failure_attempts": errors, "prose_adjudications": sum(row["disagreement"] for row in labels.values()),
        "claims": claims,
        "groups": [{"group": g, "dataset": cases[g]["dataset"], "complete": g in complete,
                    **{c: record[c] for c in CONDITIONS},
                    "absolute_near_gap": abs(cases[g]["signed_gaps"]["near"]),
                    "absolute_far_gap": abs(cases[g]["signed_gaps"]["far"])} for g, record in sorted(rates.items())],
    }
    return content


def latex_table(path, result):
    lines = [
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Cell & Returned & Retained & Misattrib. & Other & Ambig. & Omitted & New unsupported & Target IDs\\",
        r"\midrule",
    ]
    for row in result["condition_counts"]:
        n = row["claims"]
        expected = row["expected_runs"]
        entries = [
            row["condition"], f'{row["returned_runs"]}/{expected}', f'{row["correct"]}/{n}',
            str(row["misattributed"]), str(row["other_error"]), str(row["ambiguous"]), str(row["omitted"]),
            f'{row["unsupported_additions"]}/{row["additions"]}' if row["additions"] else "--",
            f'{row["correct_target_ids"]}/{n}',
        ]
        lines.append(" & ".join(entries) + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("pilot", "heldout", "all"), default="all")
    parser.add_argument("--out", type=Path, default=HERE / "tables")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = read_json(EVIDENCE / "cases.json")
    cases = {case["group"]: case for case in manifest["cases"]}
    audit_cases(manifest)
    for stage in ("pilot", "heldout") if args.phase == "all" else (args.phase,):
        result = read_stage(stage, cases)
        write_json(args.out / f"{stage}-summary.json", result)
        write_csv(args.out / f"{stage}-claims.csv", result["claims"])
        write_csv(args.out / f"{stage}-groups.csv", result["groups"])
        write_csv(args.out / f"{stage}-cells.csv", result["condition_counts"])
        write_json(args.out / f"{stage}-examples.json",
                   [row for row in result["claims"] if row["label"] != "correct"])
        latex_table(args.out / f"{stage}-table.tex", result)
        print(stage, f"{result['complete_blocks']}/{result['intended_blocks']} complete paired blocks")
        print(json.dumps(result["condition_counts"]))
        print(json.dumps(result["contrasts"]))


if __name__ == "__main__":
    main()
