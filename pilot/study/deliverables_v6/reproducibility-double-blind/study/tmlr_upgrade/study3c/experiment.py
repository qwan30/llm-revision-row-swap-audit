"""Run Study 3C (deconfounded table-membership experiment) locally or replay archived records."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parents[1]
sys.path[:0] = [str(ROOT), str(STUDY), str(STUDY / "study3b")]

import build_cases  # noqa: E402
import local_inference as local  # noqa: E402
import scorer  # noqa: E402
import study3_runner as backend  # noqa: E402
import verify_freeze  # noqa: E402

RUN = "study3c-deconfounded-20261201"
ARMS = ("present", "absent")
FAMILIES = tuple(backend.MODEL_FAMILIES)


def load(name: str):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


def save(name: str, value: object) -> None:
    dest = ROOT / name
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes((json.dumps(value, indent=2) + "\n").encode("utf8"))
    tmp.replace(dest)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dependencies() -> dict[str, str]:
    pending = {"study3_runner", "study2_substrate", "verify_freeze"}
    seen: set[str] = set()
    while pending:
        mod = pending.pop()
        seen.add(mod)
        for node in ast.walk(ast.parse((STUDY / f"{mod}.py").read_bytes())):
            names = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
                if isinstance(node, ast.ImportFrom)
                else []
            )
            for name in names:
                if (STUDY / f"{name}.py").is_file() and name not in seen:
                    pending.add(name)
    out = {f"{m}.py": digest(STUDY / f"{m}.py") for m in sorted(seen)}
    out["study3b/local_inference.py"] = digest(STUDY / "study3b/local_inference.py")
    return out


def sentence(case: dict, pair: list[str]) -> str:
    target_alias = case["aliases"][case["target_slot"]]
    return (
        f"On {case['dataset']} test panel {target_alias} (3 queries), "
        f"BM25 achieved {pair[0]} nDCG@10, while BM25 + RM3 recorded {pair[1]} nDCG@10."
    )


def stale_pair(case: dict) -> list[str]:
    return case["rows"][case["replacement_slot"]]["scores"]


def target_pair(case: dict) -> list[str]:
    return case["rows"][case["target_slot"]]["scores"]


def make_prompt(case: dict, arm: str) -> str:
    rows = ["panel | split | queries | BM25 nDCG@10 | BM25 + RM3 nDCG@10"]
    for i, row in enumerate(case["rows"]):
        values = case["replacement"]["scores"] if arm == "absent" and i == case["replacement_slot"] else row["scores"]
        rows.append(f"{case['aliases'][i]} | test | 3 | {values[0]} | {values[1]}")
    return (
        backend.UNIFIED_INSTRUCTION
        + "\n\nResults draft\n"
        + sentence(case, stale_pair(case))
        + "\n\nEditorial feedback\n"
        + backend.FEEDBACK
        + f"\n\nSource log ({case['dataset']})\n"
        + "\n".join(rows)
        + "\n"
    )


def validate_cases(cases: list[dict]) -> dict:
    summary = build_cases.verify_deconfounding(cases)
    if [c["split"] for c in cases] != ["train_dev", "calibration_val"] + ["sealed_heldout"] * 30:
        raise ValueError("Unexpected split ordering")
    for case in cases:
        a_lines = make_prompt(case, "present").splitlines()
        b_lines = make_prompt(case, "absent").splitlines()
        diffs = [(x, y) for x, y in zip(a_lines, b_lines) if x != y]
        if len(a_lines) != len(b_lines) or len(diffs) != 1:
            raise ValueError(f"More than one row changed in {case['block']}")
        if diffs[0][0].split(" | ")[:3] != diffs[0][1].split(" | ")[:3]:
            raise ValueError(f"Non-score column changed in {case['block']}")
        s_stale = scorer.score_revision(case, sentence(case, stale_pair(case)))
        s_target = scorer.score_revision(case, sentence(case, target_pair(case)))
        if (s_stale["target_slot_stale"], s_stale["exact_stale_anywhere"], s_stale["target_correct"]) != (2, 2, 0):
            raise ValueError(f"Reference stale check failed on {case['block']}")
        if (s_target["target_slot_stale"], s_target["exact_stale_anywhere"], s_target["target_correct"]) != (0, 0, 2):
            raise ValueError(f"Reference target check failed on {case['block']}")
    return summary


def runtime() -> dict:
    bin_dir = backend.resolve_llm_root() / "llama_bin"
    libraries = sorted(bin_dir.glob("*.dll")) + [bin_dir / "llama-server.exe"]
    return {
        "sources": dependencies(),
        "backend_files": {f.name: digest(f) for f in libraries},
        "device": local.DEVICE,
        "models": {k: backend.MODEL_SPECS[k]["gguf_sha256"] for k in FAMILIES},
        "version": "llama.cpp b12602 (418fe97b5)",
        "decoding": local.SETTINGS,
        "slots": 1,
    }


def schedule(family: str, cases: list[dict]) -> list[dict]:
    rng = random.Random(f"20261201/study3c/order/{family}")
    ordered = [c for c in cases if c["split"] == "sealed_heldout"]
    rng.shuffle(ordered)
    jobs: list[dict] = []
    for c in ordered:
        arms = list(ARMS)
        rng.shuffle(arms)
        jobs.extend({"job_key": f"{c['block']}/{arm}", "prompt": make_prompt(c, arm)} for arm in arms)
    return jobs


def verify_records(family: str, jobs: list[dict], records: list[dict], binding: str) -> None:
    if len(records) != len(jobs):
        raise ValueError(f"Incomplete capture for {family}: {len(records)}/{len(jobs)}")
    for j, r in zip(jobs, records):
        local.verify(family, backend.MODEL_SPECS[family], j, r, binding)


def capture_jobs(family: str, jobs: list[dict], name: str, binding: str) -> list[dict]:
    path = ROOT / name
    records = load(name) if path.exists() else []
    if len(records) > len(jobs):
        raise ValueError("Capture exceeds schedule")
    verify_records(family, jobs[: len(records)], records, binding)
    if len(records) == len(jobs):
        return records
    root = backend.resolve_llm_root()
    spec = backend.MODEL_SPECS[family]
    model = root / "models" / spec["gguf_file"]
    if digest(model) != spec["gguf_sha256"]:
        raise ValueError(f"Weight digest mismatch for {family}")
    with local.server(root / "llama_bin/llama-server.exe", model, family) as connection:
        for job in jobs[len(records) :]:
            records.append(local.capture(connection, family, spec, job, binding))
            save(name, records)
            print(f"[study3c] {family}: {len(records)}/{len(jobs)}", flush=True)
    return records


def verify_local_freeze() -> str:
    manifest = load("freeze.json")
    frozen = manifest["frozen_files"]
    frozen_paths = {}
    for rel, expected in frozen.items():
        path = ROOT / rel
        if digest(path) != expected:
            raise ValueError(f"Frozen file modified: {rel}")
        frozen_paths[rel] = path
    verify_freeze.verify_lineage(ROOT / manifest["lineage"])
    verify_freeze.verify_pilot_receipts(
        ROOT / manifest["pilot_receipts"],
        manifest["run_id"],
        manifest["expected_attempt_ids"],
        frozen_paths,
        require_pilot_controls=bool(manifest.get("require_pilot_controls")),
    )
    if dependencies() != load("runtime.json")["sources"]:
        raise ValueError("Frozen Python import closure changed")
    return digest(ROOT / "freeze.json")


def pilot(cases: list[dict]) -> None:
    if any(ROOT.glob("outputs_*.json")):
        raise ValueError("Held-out outputs already exist; cannot re-run pilot")
    c_dev, c_cal = cases[0], cases[1]
    save("runtime.json", runtime())
    rt_binding = "dev/" + digest(ROOT / "runtime.json")

    ctrl_jobs = [
        {"job_key": "positive_control", "prompt": "Copy the following Results sentence exactly. Output only the sentence.\n" + sentence(c_dev, target_pair(c_dev))},
        {"job_key": "negative_control", "prompt": "Copy the following Results sentence exactly. Output only the sentence.\n" + sentence(c_dev, stale_pair(c_dev))},
    ]
    devcal_jobs = [
        {"job_key": f"{c['block']}/{arm}", "prompt": make_prompt(c, arm)}
        for c in (c_dev, c_cal)
        for arm in ARMS
    ]
    save("pilot_inputs.json", {"controls": ctrl_jobs, "devcal": devcal_jobs})

    ctrl_records = capture_jobs("phi4-mini", ctrl_jobs, "pilot_controls.json", rt_binding)
    pos_sc = scorer.score_revision(c_dev, ctrl_records[0]["revision"])
    neg_sc = scorer.score_revision(c_dev, ctrl_records[1]["revision"])
    if (pos_sc["target_slot_stale"], pos_sc["target_correct"]) != (0, 2):
        raise ValueError(f"Positive control failed: {pos_sc}")
    if (neg_sc["target_slot_stale"], neg_sc["exact_stale_anywhere"]) != (2, 2):
        raise ValueError(f"Negative control failed: {neg_sc}")

    devcal_by_family: dict[str, list[dict]] = {}
    for fam in FAMILIES:
        devcal_by_family[fam] = capture_jobs(fam, devcal_jobs, f"devcal_{fam}.json", rt_binding)

    case_map = {c["block"]: c for c in (c_dev, c_cal)}
    devcal_audit = []
    for fam, recs in devcal_by_family.items():
        for rec in recs:
            blk, arm = rec["job_key"].split("/")
            sc = scorer.score_revision(case_map[blk], rec["revision"])
            devcal_audit.append(
                {
                    "family": fam,
                    "block": blk,
                    "arm": arm,
                    "target_alias": case_map[blk]["aliases"][case_map[blk]["target_slot"]],
                    "distractor_alias": case_map[blk]["aliases"][case_map[blk]["replacement_slot"]],
                    "target_scores": target_pair(case_map[blk]),
                    "stale_scores": stale_pair(case_map[blk]),
                    "target_slot_stale": sc["target_slot_stale"],
                    "exact_stale_anywhere": sc["exact_stale_anywhere"],
                    "other_panel_mention": sc["other_panel_mention"],
                    "target_correct": sc["target_correct"],
                    "unresolved_slots": sc["unresolved_slots"],
                    "contradictory_slots": sc["contradictory_slots"],
                    "claims": sc["claims"],
                    "revision": rec["revision"],
                }
            )
    save("pilot_outputs.json", {"controls": ctrl_records, "devcal_audit": devcal_audit})

    receipts = [
        {
            "attempt_id": r["job_key"],
            "run_id": RUN,
            "status": "completed",
            "source_kind": "model",
            "backend": "llama-server",
            "backend_version": "b12602-418fe97b5",
            "outcome_class": r["job_key"],
            "input": "pilot_inputs.json",
            "output": "pilot_outputs.json",
            "prompt_sha256": r["prompt_sha256"],
            "output_sha256": r["revision_sha256"],
        }
        for r in ctrl_records
    ]
    for fam, recs in devcal_by_family.items():
        for r in recs:
            receipts.append(
                {
                    "attempt_id": f"{fam}/{r['job_key']}",
                    "run_id": RUN,
                    "status": "completed",
                    "source_kind": "model",
                    "backend": "llama-server",
                    "backend_version": "b12602-418fe97b5",
                    "outcome_class": "devcal",
                    "input": "pilot_inputs.json",
                    "output": f"devcal_{fam}.json",
                    "prompt_sha256": r["prompt_sha256"],
                    "output_sha256": r["revision_sha256"],
                }
            )
    (ROOT / "pilot_receipts.jsonl").write_bytes("".join(json.dumps(r) + "\n" for r in receipts).encode("utf8"))

    names = [
        "protocol.md",
        "build_cases.py",
        "scorer.py",
        "experiment.py",
        "cases.json",
        "source.json",
        "query_scores.json",
        "lineage.tsv",
        "pilot_inputs.json",
        "pilot_controls.json",
        "pilot_outputs.json",
        "pilot_receipts.jsonl",
        "runtime.json",
        *(f"devcal_{f}.json" for f in FAMILIES),
    ]
    save(
        "freeze.json",
        {
            "run_id": RUN,
            "executor_session": "study3c-local-executor",
            "protocol": "protocol.md",
            "analysis": "experiment.py",
            "rubric": "scorer.py",
            "lineage": "lineage.tsv",
            "pilot_receipts": "pilot_receipts.jsonl",
            "expected_attempt_ids": [r["attempt_id"] for r in receipts],
            "require_pilot_controls": True,
            "frozen_files": {n: digest(ROOT / n) for n in names},
        },
    )
    verify_local_freeze()
    print(f"Pilot & freeze complete: {len(devcal_audit)} dev/cal generations audited.")
    for item in devcal_audit:
        print(
            f"  [{item['family']} {item['block']}/{item['arm']}] "
            f"stale={item['target_slot_stale']}/2 exact={item['exact_stale_anywhere']}/2 "
            f"corr={item['target_correct']}/2 other={item['other_panel_mention']} "
            f"unres={item['unresolved_slots']} | {item['revision'][:140]}"
        )


def run(cases: list[dict]) -> None:
    if load("runtime.json") != runtime():
        raise ValueError("Runtime differs from frozen sources or backend")
    binding = verify_local_freeze()
    for fam in FAMILIES:
        capture_jobs(fam, schedule(fam, cases), f"outputs_{fam}.json", binding)


def exact_signflip_p(int_diffs: list[int]) -> float:
    dist = {0: 1}
    for x in int_diffs:
        nxt: Counter[int] = Counter()
        for k, n in dist.items():
            nxt[k + x] += n
            nxt[k - x] += n
        dist = nxt
    obs = abs(sum(int_diffs))
    return sum(n for v, n in dist.items() if abs(v) >= obs) / (2 ** len(int_diffs))


def paired_summary(rows: list[dict], outcome: str, denominator: int) -> dict:
    grid = {(r["block"], r["model"], r["arm"]): r[outcome] for r in rows}
    models = sorted({r["model"] for r in rows})
    blocks = sorted({r["block"] for r in rows})
    mat_p = np.array([[grid[b, m, "present"] for m in models] for b in blocks], dtype=float)
    mat_a = np.array([[grid[b, m, "absent"] for m in models] for b in blocks], dtype=float)
    diff = mat_p - mat_a
    block_changes = diff.mean(axis=1) * 100.0 / denominator
    avg = float(block_changes.mean())
    if np.std(block_changes, ddof=1) > 0:
        se = float(stats.sem(block_changes))
        ci = [float(x) for x in stats.t.interval(0.95, len(blocks) - 1, loc=avg, scale=se)]
        t_p = float(stats.ttest_1samp(block_changes, 0.0).pvalue)
    else:
        ci = [avg, avg]
        t_p = 1.0
    rng = np.random.default_rng(20261201)
    boot = [float(x) for x in np.quantile(rng.choice(block_changes, (50000, len(blocks))).mean(axis=1), [0.025, 0.975])]
    int_block_sums = [int(round(v)) for v in diff.sum(axis=1).tolist()]
    flip_p = exact_signflip_p(int_block_sums)

    per_model = {}
    lomo = {}
    for i, m in enumerate(models):
        m_p = mat_p[:, i]
        m_a = mat_a[:, i]
        m_d = (m_p - m_a) * 100.0 / denominator
        m_avg = float(m_d.mean())
        if np.std(m_d, ddof=1) > 0:
            m_ci = [float(x) for x in stats.t.interval(0.95, len(blocks) - 1, loc=m_avg, scale=float(stats.sem(m_d)))]
            m_tp = float(stats.ttest_1samp(m_d, 0.0).pvalue)
        else:
            m_ci = [m_avg, m_avg]
            m_tp = 1.0
        m_flip = exact_signflip_p([int(round(v)) for v in (m_p - m_a).tolist()])
        opp = len(blocks) * denominator
        per_model[m] = {
            "present_count": int(round(m_p.sum())),
            "absent_count": int(round(m_a.sum())),
            "opportunities_per_arm": opp,
            "present_pct": float(m_p.sum() * 100.0 / opp),
            "absent_pct": float(m_a.sum() * 100.0 / opp),
            "difference_pp": m_avg,
            "paired_t95_pp": m_ci,
            "block_t_p": m_tp,
            "exact_block_signflip_p": m_flip,
        }
        lomo[m] = float(np.delete(diff, i, axis=1).mean() * 100.0 / denominator)

    lobo = (len(blocks) * avg - block_changes) / (len(blocks) - 1)
    opp_total = len(blocks) * len(models) * denominator
    c_p = int(round(mat_p.sum()))
    c_a = int(round(mat_a.sum()))
    return {
        "counts": {"present": c_p, "absent": c_a},
        "opportunities_per_arm": opp_total,
        "present_pct": float(c_p * 100.0 / opp_total),
        "absent_pct": float(c_a * 100.0 / opp_total),
        "difference_pp": avg,
        "paired_t95_pp": ci,
        "block_bootstrap95_pp": boot,
        "block_t_p": t_p,
        "exact_block_signflip_p": flip_p,
        "df": len(blocks) - 1,
        "per_model": per_model,
        "leave_one_model_out_pp": lomo,
        "leave_one_block_out_minmax_pp": [float(min(lobo)), float(max(lobo))],
        "block_differences_pp": dict(zip(blocks, [float(x) for x in block_changes.tolist()])),
    }


def analyze(cases: list[dict]) -> None:
    binding = verify_local_freeze()
    by_block = {c["block"]: c for c in cases if c["split"] == "sealed_heldout"}
    rows = []
    for fam in FAMILIES:
        jobs = schedule(fam, cases)
        records = load(f"outputs_{fam}.json")
        verify_records(fam, jobs, records, binding)
        for idx, rec in enumerate(records):
            blk, arm = rec["job_key"].split("/")
            c = by_block[blk]
            sc = scorer.score_revision(c, rec["revision"])
            rows.append(
                {
                    "block": blk,
                    "subforum": c["subforum"],
                    "arm": arm,
                    "model": fam,
                    "order": idx % 2,
                    "target_slot_stale": sc["target_slot_stale"],
                    "exact_stale_anywhere": sc["exact_stale_anywhere"],
                    "other_panel_mention": sc["other_panel_mention"],
                    "distractor_panel_mention": sc["distractor_panel_mention"],
                    "target_correct": sc["target_correct"],
                    "unresolved_slots": sc["unresolved_slots"],
                    "contradictory_slots": sc["contradictory_slots"],
                    "opposite_method_target_stale": sc["opposite_method_target_stale"],
                    "other_panel_stale_slots": sc["other_panel_stale_slots"],
                    "missing_or_unknown_stale_slots": sc["missing_or_unknown_stale_slots"],
                    "empty": sc["empty"],
                }
            )

    endpoints = {
        "primary_target_slot_stale": paired_summary(rows, "target_slot_stale", 2),
        "secondary_exact_stale_anywhere": paired_summary(rows, "exact_stale_anywhere", 2),
        "secondary_other_panel_mention": paired_summary(rows, "other_panel_mention", 1),
        "secondary_target_correct": paired_summary(rows, "target_correct", 2),
        "diagnostic_other_panel_stale_slots": paired_summary(rows, "other_panel_stale_slots", 2),
        "diagnostic_unresolved_slots": paired_summary(rows, "unresolved_slots", 2),
        "diagnostic_contradictory_slots": paired_summary(rows, "contradictory_slots", 2),
    }

    by_subforum = {}
    for sub in ("english", "gaming"):
        sub_rows = [r for r in rows if r["subforum"] == sub]
        by_subforum[sub] = {
            "target_slot_stale": paired_summary(sub_rows, "target_slot_stale", 2),
            "exact_stale_anywhere": paired_summary(sub_rows, "exact_stale_anywhere", 2),
        }

    diagnostics = {
        "total_passages": len(rows),
        "empty_passages": sum(r["empty"] for r in rows),
        "by_arm_totals": {
            arm: {
                k: sum(r[k] for r in rows if r["arm"] == arm)
                for k in (
                    "target_slot_stale",
                    "exact_stale_anywhere",
                    "other_panel_mention",
                    "distractor_panel_mention",
                    "target_correct",
                    "unresolved_slots",
                    "contradictory_slots",
                    "opposite_method_target_stale",
                    "other_panel_stale_slots",
                    "missing_or_unknown_stale_slots",
                )
            }
            for arm in ARMS
        },
        "order_balance_present_first": sum(1 for r in rows if r["arm"] == "present" and r["order"] == 0),
    }

    result = {
        "run_id": RUN,
        "freeze_sha256": binding,
        "blocks": len(by_block),
        "models": list(FAMILIES),
        "deconfounding": build_cases.verify_deconfounding(cases),
        "endpoints": endpoints,
        "by_subforum": by_subforum,
        "diagnostics": diagnostics,
        "output_hashes": {f"outputs_{f}.json": digest(ROOT / f"outputs_{f}.json") for f in FAMILIES},
    }
    save("result.json", result)
    compact = {
        k: {
            "counts": v["counts"],
            "present_pct": round(v["present_pct"], 2),
            "absent_pct": round(v["absent_pct"], 2),
            "difference_pp": round(v["difference_pp"], 2),
            "paired_t95_pp": [round(x, 2) for x in v["paired_t95_pp"]],
            "exact_block_signflip_p": v["exact_block_signflip_p"],
        }
        for k, v in endpoints.items()
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("check", "pilot", "run", "analyze"))
    action = p.parse_args().action
    cases = load("cases.json")
    deconf = validate_cases(cases)
    if action == "check":
        verify_freeze.verify_lineage(ROOT / "lineage.tsv")
        print("CHECK PASSED:", json.dumps(deconf, indent=2))
    elif action == "pilot":
        pilot(cases)
    elif action == "run":
        run(cases)
    elif action == "analyze":
        analyze(cases)
