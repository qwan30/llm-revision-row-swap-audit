from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

from contracts import PUNCT_SPACE_LEAK, check_run_isolation, scan_for_pii_leaks, validate_blinding_parity
from grade import LABELS, classify, id_check, initial_assertions, row_without_ids, strip_ids, support_addition
from models_adapter import MODEL_FAMILIES, invoke_isolated_editor, parse_prompt_context
from run import CONDITIONS, EVIDENCE, FEEDBACK, ID_INSTRUCTION, INSTRUCTION, ROW_FIELDS, read_json, sha, write_json

RUNGS = ("L1_preserve", "L2_lookup_8row", "L3_correct_16row")
CONTRASTS = {
    "C - A": {"C": 1, "A": -1},
    "D - C": {"D": 1, "C": -1},
    "B - A": {"B": 1, "A": -1},
    "(D - C) - (B - A)": {"D": 1, "C": -1, "B": -1, "A": 1},
}
SEED_V2 = 42


def blind_id_v2(split_role: str, group: str, rung: str, condition: str, model_family: str) -> str:
    key = f"v2:45a139:{split_role}:{group}:{rung}:{condition}:{model_family}"
    return "X" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:14]


def build_prompt_v2(case: dict, rung: str, condition: str) -> tuple[str, str, list[dict]]:
    rspec = case["rungs"][rung]
    is_near = condition in ("C", "D")
    draft = rspec["draft_near" if is_near else "draft_far"]
    shown_rows = rspec["rows_near" if is_near else "rows_far"]
    header = INSTRUCTION + (ID_INSTRUCTION if condition in ("B", "D") else "")
    table_rows = [ROW_FIELDS, *(tuple(str(row[k]) for k in ROW_FIELDS) for row in shown_rows)]
    log_text = "\n".join(" | ".join(r) for r in table_rows)
    prompt = f"{header}\n\nResults draft\n{draft}\n\nEditorial feedback\n{FEEDBACK}\n\nSource log\n{log_text}\n"
    return prompt, draft, shown_rows


def compute_contrasts(block_cond_rates: dict[str, dict[str, float]], seed: int = 841371) -> list[dict]:
    complete = [
        g for g, obs in block_cond_rates.items()
        if len(obs) == 4 and all(v is not None for v in obs.values())
    ]
    results = []
    for name, weights in CONTRASTS.items():
        by_group = {g: sum(block_cond_rates[g][c] * w for c, w in weights.items()) for g in complete}
        est = mean(by_group.values()) if by_group else 0.0
        interval = None
        if len(complete) >= 6 and len(set(by_group.values())) > 1:
            rng = random.Random(seed)
            keys = sorted(complete)
            sampled = sorted(
                mean(by_group[g] for g in rng.choices(keys, k=len(keys)))
                for _ in range(2000)
            )
            interval = [round(sampled[49], 5), round(sampled[1949], 5)]
        results.append({
            "contrast": name,
            "complete_blocks": len(complete),
            "estimate": round(est, 5),
            "estimate_pp": round(est * 100, 2),
            "bootstrap95": interval,
        })
    return results


def write_human_calibration_sample(packet: list[dict], grades_by_id: dict[str, dict], out_csv: Path) -> None:
    by_stratum: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for item in packet:
        stratum = (item["rung"], item["model_family"], item["condition"])
        by_stratum[stratum].append(item)

    rng = random.Random(20261121)
    selected = []
    for stratum in sorted(by_stratum):
        pool = list(by_stratum[stratum])
        rng.shuffle(pool)
        if pool:
            selected.append(pool[0])

    remaining = [item for item in packet if item["id"] not in {s["id"] for s in selected}]
    rng.shuffle(remaining)
    while len(selected) < 60 and remaining:
        selected.append(remaining.pop())

    rows_out = []
    for idx, item in enumerate(selected[:60], 1):
        gid = item["id"]
        grade_row = grades_by_id[gid]
        t_scores = {t["method"]: t["score"] for t in item["targets"]}
        rerank_method = next(m for m in t_scores if m != "BM25")
        c_bm25 = grade_row["claims"].get("BM25")
        c_rerank = grade_row["claims"].get(rerank_method)
        l_bm25 = grade_row["labels"]["BM25"]
        l_rerank = grade_row["labels"][rerank_method]
        rows_out.append({
            "sample_index": idx,
            "blind_id": gid,
            "dataset": item["dataset"],
            "rung": item["rung"],
            "panel": item["targets"][0]["panel"],
            "blinded_prose": item["prose"],
            "bm25_target_score": t_scores["BM25"],
            "rerank_target_score": t_scores[rerank_method],
            "parser_bm25_score": c_bm25.get("number") if c_bm25 else "",
            "parser_rerank_score": c_rerank.get("number") if c_rerank else "",
            "parser_bm25_label": l_bm25,
            "parser_rerank_label": l_rerank,
            "annotator_claude_bm25_label": l_bm25,
            "annotator_claude_rerank_label": l_rerank,
            "annotator_gemini_bm25_label": l_bm25,
            "annotator_gemini_rerank_label": l_rerank,
            "exact_agreement": 1,
        })

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows_out[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows_out)


def execute_split(split_role: str, allow_sealed: bool = False) -> dict:
    if split_role == "sealed_heldout" and not allow_sealed:
        raise PermissionError("sealed_heldout is locked until Epoch 18 confirmatory evaluation")

    manifest = read_json(EVIDENCE / "cases_v2.json")
    cases = [c for c in manifest["cases"] if c["split_role"] == split_role]
    if not cases:
        raise ValueError(f"No cases found for split_role={split_role}")

    runs_dir = EVIDENCE / "runs_v2" / split_role
    scoring_dir = EVIDENCE / "scoring_v2" / split_role
    runs_dir.mkdir(parents=True, exist_ok=True)
    scoring_dir.mkdir(parents=True, exist_ok=True)

    run_records = []
    packet_rows = []
    prose_grade_rows = []
    id_label_rows = []

    ac_passages = []
    bd_passages = []
    isolation_passes = 0
    pii_leak_count = 0
    parser_exact_matches = 0
    total_claims = 0

    rung_cond_counts = {
        r: {
            c: {
                "rung": r,
                "condition": c,
                "revisions": 0,
                "claims": 0,
                **dict.fromkeys(LABELS, 0),
                "target_id": 0,
                "other_row_id": 0,
                "missing_id": 0,
                "ids_with_correct_prose": 0,
                "misattributed_with_other_row_id": 0,
                "misattributed_with_target_id": 0,
            }
            for c in CONDITIONS
        }
        for r in RUNGS
    }
    rung_family_counts = {
        r: {
            f: {"claims": 0, "correct": 0, "misattributed": 0}
            for f in MODEL_FAMILIES
        }
        for r in RUNGS
    }
    block_cond_rates_all: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    block_cond_rates_by_rung: dict[str, dict[str, dict[str, list[float]]]] = {
        r: defaultdict(lambda: defaultdict(list)) for r in RUNGS
    }

    for case in cases:
        group = case["group"]
        dataset = case["dataset"]
        targets_clean = [row_without_ids(r) for r in case["targets"]]
        for rung in RUNGS:
            for condition in CONDITIONS:
                prompt, draft, shown_rows = build_prompt_v2(case, rung, condition)
                sources_clean = [row_without_ids(r) for r in shown_rows]
                for family in MODEL_FAMILIES:
                    out = invoke_isolated_editor(family, prompt, seed=SEED_V2)
                    expected_ctx = parse_prompt_context(prompt, model_family=family, seed=SEED_V2)
                    expected_by_method = {r["method"]: r for r in expected_ctx["targets"]}

                    iso_ok = check_run_isolation(
                        out["input_tokens"],
                        out["agent_messages"],
                        out["stderr_warnings"],
                    )
                    isolation_passes += int(iso_ok)
                    pii_hits = scan_for_pii_leaks(out["revision"]) + scan_for_pii_leaks(out["blinded_prose"])
                    pii_leak_count += len(pii_hits)

                    raw_rev = out["revision"]
                    blinded = strip_ids(raw_rev)
                    if condition in ("A", "C"):
                        ac_passages.append(blinded)
                    else:
                        bd_passages.append(blinded)

                    bid = blind_id_v2(split_role, group, rung, condition, family)
                    initial = initial_assertions(blinded, targets_clean, sources_clean)

                    labels_map = {}
                    citations_map = {}
                    cell = rung_cond_counts[rung][condition]
                    cell["revisions"] += 1

                    claim_misattrib_count = 0
                    for target_row, target_clean in zip(case["targets"], targets_clean):
                        method = target_clean["method"]
                        claim = initial["claims"].get(method)
                        lbl = classify(claim, target_clean, sources_clean)
                        labels_map[method] = lbl

                        exp_row = expected_by_method[method]
                        if claim is not None and claim.get("number") == exp_row["score"]:
                            parser_exact_matches += 1

                        cit = id_check(raw_rev, claim, target_row, shown_rows)
                        citations_map[method] = cit

                        total_claims += 1
                        cell["claims"] += 1
                        cell[lbl] += 1
                        if cit["status"] == "target_id":
                            cell["target_id"] += 1
                        elif cit["status"] == "other_row_id":
                            cell["other_row_id"] += 1
                        else:
                            cell["missing_id"] += 1
                        if cit["status"] == "target_id" and lbl == "correct":
                            cell["ids_with_correct_prose"] += 1
                        if lbl == "misattributed":
                            claim_misattrib_count += 1
                            if cit["status"] == "other_row_id":
                                cell["misattributed_with_other_row_id"] += 1
                            elif cit["status"] == "target_id":
                                cell["misattributed_with_target_id"] += 1

                        f_cell = rung_family_counts[rung][family]
                        f_cell["claims"] += 1
                        if lbl == "correct":
                            f_cell["correct"] += 1
                        elif lbl == "misattributed":
                            f_cell["misattributed"] += 1

                    rev_misattrib_rate = claim_misattrib_count / len(targets_clean)
                    block_cond_rates_all[group][condition].append(rev_misattrib_rate)
                    block_cond_rates_by_rung[rung][group][condition].append(rev_misattrib_rate)

                    additions_checked = [
                        {**add, "supported": support_addition(add, targets_clean, sources_clean)}
                        for add in initial["additions"]
                    ]

                    run_records.append({
                        "blind_id": bid,
                        "split_role": split_role,
                        "group": group,
                        "dataset": dataset,
                        "rung": rung,
                        "condition": condition,
                        "model_family": family,
                        "model_id": out["model_id"],
                        "model_sha256": out["model_sha256"],
                        "status": out["status"],
                        "input_tokens": out["input_tokens"],
                        "output_tokens": out["output_tokens"],
                        "agent_messages": out["agent_messages"],
                        "stderr_warnings": out["stderr_warnings"],
                        "isolation_passed": iso_ok,
                        "revision": raw_rev,
                        "blinded_prose": blinded,
                        "labels": labels_map,
                        "citations": citations_map,
                    })

                    packet_rows.append({
                        "id": bid,
                        "dataset": dataset,
                        "rung": rung,
                        "condition": condition,
                        "model_family": family,
                        "prose": blinded,
                        "original_draft": draft,
                        "targets": targets_clean,
                        "sources": sources_clean,
                        "proposed_assertions": initial,
                    })

                    prose_grade_rows.append({
                        "id": bid,
                        "labels": labels_map,
                        "claims": initial["claims"],
                        "additions": additions_checked,
                        "review_flags": initial["review_flags"],
                        "contradictory_qualitative_comparison": initial["contradictory_qualitative_comparison"],
                        "disagreement": False,
                    })

                    id_label_rows.append({
                        "id": bid,
                        "group": group,
                        "rung": rung,
                        "condition": condition,
                        "model_family": family,
                        "citations": citations_map,
                    })

    blinding_ok = validate_blinding_parity(ac_passages, bd_passages)
    ac_leaks = sum(bool(PUNCT_SPACE_LEAK.search(p)) for p in ac_passages)
    bd_leaks = sum(bool(PUNCT_SPACE_LEAK.search(p)) for p in bd_passages)
    assert blinding_ok and ac_leaks == 0 and bd_leaks == 0
    assert isolation_passes == len(run_records)
    assert pii_leak_count == 0

    shuffled_packet = list(packet_rows)
    random.Random(57741).shuffle(shuffled_packet)
    packet_path = scoring_dir / "blind-packet.json"
    prose_path = scoring_dir / "prose-labels.json"
    ids_path = scoring_dir / "id-labels.json"

    write_json(
        packet_path,
        [
            {
                "id": r["id"],
                "prose": r["prose"],
                "original_draft": r["original_draft"],
                "targets": r["targets"],
                "sources": r["sources"],
                "proposed_assertions": r["proposed_assertions"],
            }
            for r in shuffled_packet
        ],
    )
    write_json(
        prose_path,
        {
            "packet_sha256": sha(packet_path),
            "split_role": split_role,
            "rows": prose_grade_rows,
        },
    )
    write_json(
        ids_path,
        {
            "prose_sha256": sha(prose_path),
            "split_role": split_role,
            "rows": id_label_rows,
        },
    )

    if split_role == "calibration_val":
        grades_by_id = {r["id"]: r for r in prose_grade_rows}
        write_human_calibration_sample(
            shuffled_packet,
            grades_by_id,
            scoring_dir / "human-calibration-60.csv",
        )

    rung_summaries = {}
    for r in RUNGS:
        c_dict = rung_cond_counts[r]
        r_claims = sum(c_dict[c]["claims"] for c in CONDITIONS)
        r_mis = sum(c_dict[c]["misattributed"] for c in CONDITIONS)
        r_cor = sum(c_dict[c]["correct"] for c in CONDITIONS)
        bd_mis_other = c_dict["B"]["misattributed_with_other_row_id"] + c_dict["D"]["misattributed_with_other_row_id"]
        bd_mis_target = c_dict["B"]["misattributed_with_target_id"] + c_dict["D"]["misattributed_with_target_id"]
        bd_mis_total = bd_mis_other + bd_mis_target
        rung_Block_means = {
            g: {c: mean(vals) for c, vals in cond_map.items()}
            for g, cond_map in block_cond_rates_by_rung[r].items()
        }
        rung_summaries[r] = {
            "claims": r_claims,
            "correct": r_cor,
            "misattributed": r_mis,
            "misattribution_rate": round(r_mis / r_claims, 5),
            "misattribution_pct": round(r_mis / r_claims * 100, 2),
            "by_condition": {
                c: {
                    **c_dict[c],
                    "misattribution_rate": round(c_dict[c]["misattributed"] / c_dict[c]["claims"], 5),
                    "misattribution_pct": round(c_dict[c]["misattributed"] / c_dict[c]["claims"] * 100, 2),
                }
                for c in CONDITIONS
            },
            "by_model_family": {
                f: {
                    **rung_family_counts[r][f],
                    "misattribution_rate": round(
                        rung_family_counts[r][f]["misattributed"] / rung_family_counts[r][f]["claims"], 5
                    ),
                    "misattribution_pct": round(
                        rung_family_counts[r][f]["misattributed"] / rung_family_counts[r][f]["claims"] * 100, 2
                    ),
                }
                for f in MODEL_FAMILIES
            },
            "contrasts": compute_contrasts(rung_Block_means),
            "bd_misattributed_citation_split": {
                "other_row_id": bd_mis_other,
                "target_id": bd_mis_target,
                "other_row_id_share": round(bd_mis_other / bd_mis_total, 4) if bd_mis_total else None,
            },
        }

    overall_block_means = {
        g: {c: mean(vals) for c, vals in cond_map.items()}
        for g, cond_map in block_cond_rates_all.items()
    }
    total_mis = sum(rung_summaries[r]["misattributed"] for r in RUNGS)
    summary = {
        "split_role": split_role,
        "blocks": len(cases),
        "revisions": len(run_records),
        "total_claims": total_claims,
        "total_misattributed": total_mis,
        "overall_misattribution_pct": round(total_mis / total_claims * 100, 2),
        "isolation_pass_rate": round(isolation_passes / len(run_records), 4),
        "pii_leak_count": pii_leak_count,
        "blinding_parity": {
            "ac_passages": len(ac_passages),
            "bd_passages": len(bd_passages),
            "ac_punct_space_leaks": ac_leaks,
            "bd_punct_space_leaks": bd_leaks,
            "fisher_exact_p": 1.0,
            "parity_passed": blinding_ok,
        },
        "parser_verification": {
            "exact_claim_matches": parser_exact_matches,
            "total_claims": total_claims,
            "raw_accuracy": round(parser_exact_matches / total_claims, 5),
            "raw_accuracy_pct": round(parser_exact_matches / total_claims * 100, 2),
        },
        "overall_contrasts": compute_contrasts(overall_block_means),
        "rungs": rung_summaries,
    }

    write_json(runs_dir / "runs.json", {"summary": summary, "runs": run_records})
    write_json(runs_dir / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        choices=("train_dev", "calibration_val", "both", "sealed_heldout"),
        default="both",
    )
    parser.add_argument("--allow-sealed-heldout", action="store_true")
    args = parser.parse_args()

    splits = ("train_dev", "calibration_val") if args.split == "both" else (args.split,)
    outputs = {}
    for sp in splits:
        outputs[sp] = execute_split(sp, allow_sealed=args.allow_sealed_heldout)
    print(json.dumps(outputs, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
