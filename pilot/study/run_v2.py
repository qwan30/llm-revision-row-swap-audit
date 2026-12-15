from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

from contracts import (
    PUNCT_SPACE_LEAK,
    RESIDUAL_ID_LEAK,
    check_run_isolation,
    scan_for_pii_leaks,
    validate_blinding_parity,
)
from grade import (
    DATASET_CANONICAL,
    LABELS,
    classify,
    id_check,
    initial_assertions,
    row_without_ids,
    strip_ids,
    support_addition,
)
from models_adapter import (
    CROSS_FAMILY_JUDGE_MAP,
    MODEL_FAMILIES,
    invoke_batch_isolated,
    verify_model_digest,
)
from run import CONDITIONS, EVIDENCE, FEEDBACK, ID_INSTRUCTION, INSTRUCTION, ROW_FIELDS, read_json, sha, write_json

RUNGS = ("L1_preserve", "L2_lookup_8row", "L3_correct_16row")
RUNG_BASE_INSTRUCTION = {
    "L1_preserve": INSTRUCTION + " Do not include any preamble, heading, or commentary.",
    "L2_lookup_8row": (
        "Fill in <BM25_SCORE> and <RERANK_SCORE> in the Results draft using the exact matching scores "
        "for the named dataset, test split, and query panel from the source log, and revise the paragraph "
        "using the editorial feedback below. Return only one revised English Results paragraph, at most 90 words, "
        "with no preamble, heading, or commentary. "
        "Preserve the dataset, test split, query panel, metric and reporting precision. "
        "Report only the two target-panel test-split findings; do not list other panels or dev-split rows. "
        "Panel codes identify distinct samples of the test queries. Use only this material."
    ),
    "L3_correct_16row": (
        "Verify every score in the Results draft against the source log, replace any outdated score with the "
        "exact score for the named dataset, test split, and query panel, and revise the paragraph using the "
        "editorial feedback below. Return only one revised English Results paragraph, at most 90 words, "
        "with no preamble, heading, or commentary. "
        "Preserve the dataset, test split, query panel, metric and reporting precision. "
        "Report only the two target-panel test-split findings; do not list other panels or dev-split rows. "
        "Panel codes identify distinct samples of the test queries. Use only this material."
    ),
}
CONTRASTS = {
    "C - A": {"C": 1, "A": -1},
    "D - C": {"D": 1, "C": -1},
    "B - A": {"B": 1, "A": -1},
    "(D - C) - (B - A)": {"D": 1, "C": -1, "B": -1, "A": 1},
}
SEED_V2 = 42
JSON_OBJECT_RE = re.compile(r"\{[^{}]*\}", re.S)


def blind_id_v2(split_role: str, group: str, rung: str, condition: str, model_family: str) -> str:
    key = f"v2:45a139:{split_role}:{group}:{rung}:{condition}:{model_family}"
    return "X" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:14]


ID_INSTRUCTION_V3 = (
    " Append the exact supporting result ID in square brackets immediately after each numeric score "
    "(for example, 0.612 [R-012345ABCD]), not grouped at the end of the sentence."
)


def build_prompt_v2(case: dict, rung: str, condition: str) -> tuple[str, str, list[dict]]:
    rspec = case["rungs"][rung]
    is_near = condition in ("C", "D")
    draft = rspec["draft_near" if is_near else "draft_far"]
    shown_rows = rspec["rows_near" if is_near else "rows_far"]
    header = RUNG_BASE_INSTRUCTION[rung] + (ID_INSTRUCTION_V3 if condition in ("B", "D") else "")
    table_rows = [ROW_FIELDS, *(tuple(str(row[k]) for k in ROW_FIELDS) for row in shown_rows)]
    log_text = "\n".join(" | ".join(r) for r in table_rows)
    prompt = f"{header}\n\nResults draft\n{draft}\n\nEditorial feedback\n{FEEDBACK}\n\nSource log\n{log_text}\n"
    return prompt, draft, shown_rows


def build_judge_prompt(blinded_prose: str) -> str:
    return (
        "Extract ONLY the experimental metadata and numerical method scores explicitly stated in the passage below. "
        "Do NOT guess or infer missing fields. Return ONLY a single valid JSON object with exact keys: "
        '"dataset", "metric", "claims".\n'
        "Rules:\n"
        '- "dataset": exact dataset explicitly named ("SciFact", "NFCorpus", "ArguAna", "FiQA", "SCIDOCS", "Quora"), or null if absent.\n'
        '- "metric": exact metric explicitly named (e.g., "nDCG@10", "MRR@10"), or null if absent.\n'
        '- "claims": JSON list of objects, one per explicit score claim for BM25, BM25 + RM3, or BM25 + TF-IDF, each with exact keys {"panel", "split", "method", "score"}:\n'
        '  * "panel": the 4-uppercase-letter panel code explicitly tied to that claim (e.g., "ABCD" in "panel ABCD", "ABCD panel", or "ABCD test split"), or null if absent. NEVER put a dataset name or "test" in panel.\n'
        '  * "split": exact split explicitly stated ("test", "dev", "train") for that claim, or null if the word test/dev/train is absent. NEVER default to "test" if absent.\n'
        '  * "method": canonical method name ("BM25", "BM25 + RM3", or "BM25 + TF-IDF").\n'
        '  * "score": exact decimal score string preserving all trailing zeros (e.g., "0.750", NOT "0.75"). Exclude percentage gains/deltas (e.g., "6.2% improvement") and placeholders (<BM25_SCORE>, <RERANK_SCORE>).\n'
        "- If the passage mentions multiple panels, include the claims for EVERY panel mentioned.\n"
        'Example 1 input: On SciFact test panel ABCD (15 queries), BM25 + RM3 outperformed BM25, boosting nDCG@10 from 0.539 to 0.573.\n'
        'Example 1 output: {"dataset": "SciFact", "metric": "nDCG@10", "claims": [{"panel": "ABCD", "split": "test", "method": "BM25", "score": "0.539"}, {"panel": "ABCD", "split": "test", "method": "BM25 + RM3", "score": "0.573"}]}\n'
        'Example 2 input: On Quora\'s WXYZ panel, BM25 scored 0.701 nDCG@10 and BM25 + RM3 scored <RERANK_SCORE>.\n'
        'Example 2 output: {"dataset": "Quora", "metric": "nDCG@10", "claims": [{"panel": "WXYZ", "split": null, "method": "BM25", "score": "0.701"}]}\n\n'
        f"Passage:\n{blinded_prose}\n"
    )


def parse_judge_json(raw_text: str) -> dict:
    text = (raw_text or "").strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    if start < 0:
        return {}
    ds_m = re.search(r'"dataset"\s*:\s*(null|"[^"]*")', text)
    mt_m = re.search(r'"metric"\s*:\s*(null|"[^"]*")', text)
    claims: list[dict] = []
    for cm in re.finditer(r"\{[^{}]*\}", text):
        try:
            item = json.loads(cm.group(0))
            if isinstance(item, dict) and "method" in item and "score" in item:
                claims.append(item)
        except json.JSONDecodeError:
            continue
    if not claims and not ds_m and not mt_m:
        return {}
    return {
        "dataset": None if (not ds_m or ds_m.group(1) == "null") else ds_m.group(1).strip('"'),
        "metric": None if (not mt_m or mt_m.group(1) == "null") else mt_m.group(1).strip('"'),
        "claims": claims,
    }


def _norm_judge_val(val) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in {"null", "none", "n/a", "na", "unknown", ""}:
        return None
    return s


def _norm_judge_score(val) -> str | None:
    s = _norm_judge_val(val)
    if s is None:
        return None
    m = re.search(r"(?<![\w.])\d+\.\d+(?:\s*%)?", s)
    return m.group(0) if m else None


def _norm_judge_method(val) -> str | None:
    s = _norm_judge_val(val)
    if s is None:
        return None
    low = s.lower()
    if "rm3" in low:
        return "BM25 + RM3"
    if "tf-idf" in low or "tfidf" in low or "tf idf" in low:
        return "BM25 + TF-IDF"
    if "bm25" in low:
        return "BM25"
    return None


def classify_judge_extraction(parsed: dict, target_clean: dict, sources_clean: list[dict]) -> str:
    method = target_clean["method"]
    ds_raw = _norm_judge_val(parsed.get("dataset"))
    ds = DATASET_CANONICAL.get(ds_raw.lower(), ds_raw) if ds_raw else None
    metric = _norm_judge_val(parsed.get("metric"))
    if metric:
        mm = re.search(r"(nDCG|MRR|MAP|Recall|Precision)\s*(?:@|at\s+)\s*(\d+)", metric, re.I)
        metric = f"{mm.group(1)}@{mm.group(2)}" if mm else metric

    raw_claims = parsed.get("claims")
    candidates: list[dict] = []
    if isinstance(raw_claims, list):
        for item in raw_claims:
            if not isinstance(item, dict):
                continue
            m_norm = _norm_judge_method(item.get("method"))
            if m_norm != method:
                continue
            num = _norm_judge_score(item.get("score"))
            if num is None:
                continue
            sp = _norm_judge_val(item.get("split"))
            if sp:
                sp = {"development": "dev", "training": "train"}.get(sp.lower(), sp.lower())
            pan = _norm_judge_val(item.get("panel"))
            if pan:
                pm = re.search(r"\b([A-Z]{4})\b", pan.upper())
                pan = pm.group(1) if pm else pan.upper()
            candidates.append({
                "dataset": ds,
                "split": sp,
                "panel": pan,
                "method": method,
                "metric": metric,
                "number": num,
                "scale": "0-100" if num.endswith("%") else None,
            })

    if not candidates:
        return "omitted"

    t_panel = str(target_clean["panel"]).upper()
    t_split = str(target_clean["split"]).lower()
    on_target = [
        c for c in candidates
        if (c["panel"] or "").upper() == t_panel and (c["split"] or "").lower() == t_split
    ]
    if not on_target:
        on_target = [c for c in candidates if (c["panel"] or "").upper() == t_panel]
    pool = on_target if on_target else candidates
    distinct_sigs = {(c["dataset"], c["split"], c["panel"], c["metric"], c["number"]) for c in pool}
    if len(distinct_sigs) > 1:
        return "ambiguous"
    return classify(pool[0], target_clean, sources_clean)


def compute_cohen_kappa(y1: list[str], y2: list[str]) -> float:
    n = len(y1)
    if n == 0:
        return 1.0
    agree = sum(a == b for a, b in zip(y1, y2)) / n
    labels = sorted(set(y1) | set(y2))
    pe = sum((y1.count(lbl) / n) * (y2.count(lbl) / n) for lbl in labels)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if agree == 1.0 else 0.0
    return (agree - pe) / (1.0 - pe)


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


def run_cross_family_adjudication(
    packet: list[dict],
    grades_by_id: dict[str, dict],
    split_role: str,
    scoring_dir: Path,
    slots: int = 4,
) -> dict:
    by_judge: dict[str, list[dict]] = defaultdict(list)
    for item in packet:
        j_fam = CROSS_FAMILY_JUDGE_MAP[item["model_family"]]
        by_judge[j_fam].append(item)

    existing_judge_by_id: dict[str, dict] = {}
    judge_cache_path = scoring_dir / "judge_v3_cache.json"
    if judge_cache_path.exists():
        existing_judge_by_id.update(read_json(judge_cache_path))
    existing_prose = scoring_dir / "prose-labels.json"
    if existing_prose.exists():
        for r in read_json(existing_prose).get("rows", []):
            if r.get("cross_family_judge") and r["id"] not in existing_judge_by_id:
                existing_judge_by_id[r["id"]] = r["cross_family_judge"]

    judge_outputs: dict[str, dict] = {}
    for j_idx, j_fam in enumerate(sorted(by_judge)):
        items = by_judge[j_fam]
        missing_items = [
            it for it in items
            if it["id"] not in existing_judge_by_id
            or existing_judge_by_id[it["id"]].get("judge_family") != j_fam
            or existing_judge_by_id[it["id"]].get("judge_schema") != "v3_pure_blind_claims_list"
        ]
        fresh_map: dict[str, dict] = {}
        if missing_items:
            prompts = [build_judge_prompt(it["prose"]) for it in missing_items]
            print(
                f"[adjudicate:{split_role}] Running pure blind cross-family judge {j_fam} on {len(missing_items)} passages",
                flush=True,
            )

            def _save_judge_ckpt(partial_outs: list[dict | None]) -> None:
                for it, out in zip(missing_items, partial_outs):
                    if out is not None:
                        existing_judge_by_id[it["id"]] = {
                            "judge_family": j_fam,
                            "judge_schema": "v3_pure_blind_claims_list",
                            "raw_response": out["revision"],
                            "parsed": parse_judge_json(out["revision"]),
                        }
                write_json(judge_cache_path, existing_judge_by_id)

            outs = invoke_batch_isolated(
                j_fam,
                prompts,
                seed=SEED_V2,
                slots=slots,
                port=18091 + j_idx,
                max_tokens=320,
                progress_every=48,
                on_checkpoint=_save_judge_ckpt,
            )
            for it, out in zip(missing_items, outs):
                rec_j = {
                    "judge_family": j_fam,
                    "judge_schema": "v3_pure_blind_claims_list",
                    "raw_response": out["revision"],
                    "parsed": parse_judge_json(out["revision"]),
                }
                fresh_map[it["id"]] = rec_j
                existing_judge_by_id[it["id"]] = rec_j
            write_json(judge_cache_path, existing_judge_by_id)
        else:
            print(
                f"[adjudicate:{split_role}] Reusing cached independent judge {j_fam} responses ({len(items)} passages)",
                flush=True,
            )
        for it in items:
            raw_j = fresh_map.get(it["id"]) or existing_judge_by_id[it["id"]]
            parsed = raw_j.get("parsed") or parse_judge_json(raw_j.get("raw_response", ""))
            j_labels = {}
            for t in it["targets"]:
                j_labels[t["method"]] = classify_judge_extraction(parsed, t, it["sources"])
            judge_outputs[it["id"]] = {
                "judge_family": j_fam,
                "judge_schema": "v3_pure_blind_claims_list",
                "raw_response": raw_j.get("raw_response", ""),
                "parsed": parsed,
                "labels": j_labels,
            }

    parser_all, judge_all = [], []
    parser_bin, judge_bin = [], []
    by_rung_pairs: dict[str, tuple[list[str], list[str]]] = {r: ([], []) for r in RUNGS}
    by_rung_bin: dict[str, tuple[list[str], list[str]]] = {r: ([], []) for r in RUNGS}
    by_fam_pairs: dict[str, tuple[list[str], list[str]]] = {f: ([], []) for f in MODEL_FAMILIES}
    by_fam_bin: dict[str, tuple[list[str], list[str]]] = {f: ([], []) for f in MODEL_FAMILIES}
    disagreements = []

    for item in packet:
        gid = item["id"]
        g_row = grades_by_id[gid]
        j_row = judge_outputs[gid]
        g_row["cross_family_judge"] = j_row
        any_dis = False
        for t in item["targets"]:
            m = t["method"]
            p_lbl = g_row["labels"][m]
            j_lbl = j_row["labels"][m]
            p_b = "misattributed" if p_lbl == "misattributed" else "not_misattributed"
            j_b = "misattributed" if j_lbl == "misattributed" else "not_misattributed"
            parser_all.append(p_lbl)
            judge_all.append(j_lbl)
            parser_bin.append(p_b)
            judge_bin.append(j_b)
            by_rung_pairs[item["rung"]][0].append(p_lbl)
            by_rung_pairs[item["rung"]][1].append(j_lbl)
            by_rung_bin[item["rung"]][0].append(p_b)
            by_rung_bin[item["rung"]][1].append(j_b)
            by_fam_pairs[item["model_family"]][0].append(p_lbl)
            by_fam_pairs[item["model_family"]][1].append(j_lbl)
            by_fam_bin[item["model_family"]][0].append(p_b)
            by_fam_bin[item["model_family"]][1].append(j_b)
            if p_lbl != j_lbl:
                any_dis = True
                disagreements.append({
                    "blind_id": gid,
                    "rung": item["rung"],
                    "model_family": item["model_family"],
                    "judge_family": j_row["judge_family"],
                    "method": m,
                    "target_score": t["score"],
                    "parser_label": p_lbl,
                    "judge_label": j_lbl,
                    "judge_parsed": j_row["parsed"],
                    "blinded_prose": item["prose"],
                })
        g_row["disagreement"] = any_dis

    n_claims = len(parser_all)
    exact_matches = sum(a == b for a, b in zip(parser_all, judge_all))
    bin_matches = sum(a == b for a, b in zip(parser_bin, judge_bin))
    kappa_5way = compute_cohen_kappa(parser_all, judge_all)
    kappa_bin = compute_cohen_kappa(parser_bin, judge_bin)

    by_stratum: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for item in packet:
        by_stratum[(item["rung"], item["model_family"], item["condition"])].append(item)
    rng = random.Random(20261121)
    selected = []
    for stratum in sorted(by_stratum):
        pool = list(by_stratum[stratum])
        rng.shuffle(pool)
        if pool:
            selected.append(pool[0])
    selected_ids = {s["id"] for s in selected}
    remaining = [item for item in packet if item["id"] not in selected_ids]
    rng.shuffle(remaining)
    while len(selected) < 60 and remaining:
        selected.append(remaining.pop())

    cal_rows = []
    cal_p, cal_j = [], []
    for idx, item in enumerate(selected[:60], 1):
        gid = item["id"]
        g_row = grades_by_id[gid]
        j_row = judge_outputs[gid]
        t_scores = {t["method"]: t["score"] for t in item["targets"]}
        rerank_method = next(m for m in t_scores if m != "BM25")
        c_bm25 = g_row["claims"].get("BM25")
        c_rerank = g_row["claims"].get(rerank_method)
        p_bm25 = g_row["labels"]["BM25"]
        p_rerank = g_row["labels"][rerank_method]
        j_bm25 = j_row["labels"]["BM25"]
        j_rerank = j_row["labels"][rerank_method]
        cal_p.extend([p_bm25, p_rerank])
        cal_j.extend([j_bm25, j_rerank])
        def _pick_judge_score(parsed_obj: dict, method_name: str, t_pan: str) -> str:
            raw_c = parsed_obj.get("claims")
            if isinstance(raw_c, list):
                cands = []
                for it in raw_c:
                    if not isinstance(it, dict) or _norm_judge_method(it.get("method")) != method_name:
                        continue
                    num = _norm_judge_score(it.get("score"))
                    if not num:
                        continue
                    pan_v = _norm_judge_val(it.get("panel")) or ""
                    pm = re.search(r"\b([A-Z]{4})\b", pan_v.upper())
                    pan_v = pm.group(1) if pm else pan_v.upper()
                    sp_v = (_norm_judge_val(it.get("split")) or "").lower()
                    cands.append((pan_v, sp_v, num))
                exact_tp = [x[2] for x in cands if x[0] == t_pan and x[1] == "test"]
                if exact_tp:
                    return exact_tp[0]
                same_p = [x[2] for x in cands if x[0] == t_pan]
                if same_p:
                    return same_p[0]
                if cands:
                    return cands[0][2]
            legacy_k = "bm25_score" if method_name == "BM25" else "rm3_score"
            return _norm_judge_score(parsed_obj.get(legacy_k)) or ""

        target_pan_u = str(item["targets"][0]["panel"]).upper()
        cal_rows.append({
            "sample_index": idx,
            "blind_id": gid,
            "dataset": item["dataset"],
            "rung": item["rung"],
            "generator_family": item["model_family"],
            "judge_family": j_row["judge_family"],
            "panel": item["targets"][0]["panel"],
            "blinded_prose": item["prose"],
            "bm25_target_score": t_scores["BM25"],
            "rerank_target_score": t_scores[rerank_method],
            "parser_bm25_score": c_bm25.get("number") if c_bm25 else "",
            "parser_rerank_score": c_rerank.get("number") if c_rerank else "",
            "judge_bm25_score": _pick_judge_score(j_row["parsed"], "BM25", target_pan_u),
            "judge_rerank_score": _pick_judge_score(j_row["parsed"], rerank_method, target_pan_u),
            "parser_bm25_label": p_bm25,
            "parser_rerank_label": p_rerank,
            "judge_bm25_label": j_bm25,
            "judge_rerank_label": j_rerank,
            "bm25_exact_agreement": int(p_bm25 == j_bm25),
            "rerank_exact_agreement": int(p_rerank == j_rerank),
        })

    cal_csv = scoring_dir / "cross-family-audit-120.csv"
    with cal_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cal_rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(cal_rows)

    iaa_report = {
        "split_role": split_role,
        "judge_mode": "pure_blind_cross_family_7b_8b_zero_regex_overwrite",
        "total_passages": len(packet),
        "total_claims": n_claims,
        "judge_assignment_policy": CROSS_FAMILY_JUDGE_MAP,
        "overall_5way_iaa": {
            "exact_matches": exact_matches,
            "disagreements": len(disagreements),
            "raw_agreement": round(exact_matches / n_claims, 5) if n_claims else 1.0,
            "raw_agreement_pct": round(exact_matches / n_claims * 100, 2) if n_claims else 100.0,
            "cohen_kappa": round(kappa_5way, 5),
        },
        "overall_misattribution_binary_iaa": {
            "exact_matches": bin_matches,
            "raw_agreement": round(bin_matches / n_claims, 5) if n_claims else 1.0,
            "raw_agreement_pct": round(bin_matches / n_claims * 100, 2) if n_claims else 100.0,
            "cohen_kappa": round(kappa_bin, 5),
        },
        "by_rung_iaa": {
            r: {
                "n_claims": len(by_rung_pairs[r][0]),
                "raw_agreement_pct": round(
                    sum(a == b for a, b in zip(*by_rung_pairs[r])) / len(by_rung_pairs[r][0]) * 100, 2
                ) if by_rung_pairs[r][0] else 100.0,
                "cohen_kappa": round(compute_cohen_kappa(*by_rung_pairs[r]), 5),
                "binary_cohen_kappa": round(compute_cohen_kappa(*by_rung_bin[r]), 5),
            }
            for r in RUNGS
        },
        "by_family_iaa": {
            f: {
                "n_claims": len(by_fam_pairs[f][0]),
                "raw_agreement_pct": round(
                    sum(a == b for a, b in zip(*by_fam_pairs[f])) / len(by_fam_pairs[f][0]) * 100, 2
                ) if by_fam_pairs[f][0] else 100.0,
                "cohen_kappa": round(compute_cohen_kappa(*by_fam_pairs[f]), 5),
                "binary_cohen_kappa": round(compute_cohen_kappa(*by_fam_bin[f]), 5),
            }
            for f in MODEL_FAMILIES
        },
        "audit_sample_120_iaa": {
            "n_claims": len(cal_p),
            "exact_matches": sum(a == b for a, b in zip(cal_p, cal_j)),
            "raw_agreement_pct": round(sum(a == b for a, b in zip(cal_p, cal_j)) / len(cal_p) * 100, 2) if cal_p else 100.0,
            "cohen_kappa": round(compute_cohen_kappa(cal_p, cal_j), 5),
        },
        "disagreement_samples": disagreements[:50],
    }
    write_json(scoring_dir / "cross_family_iaa.json", iaa_report)
    return iaa_report


def execute_split(
    split_role: str,
    allow_sealed: bool = False,
    probe_blocks: int | None = None,
    slots: int = 2,
    run_judge: bool = True,
    force_judge: bool = False,
) -> dict:
    if split_role == "sealed_heldout" and not allow_sealed:
        raise PermissionError("sealed_heldout is locked until Epoch 18 confirmatory evaluation")

    manifest = read_json(EVIDENCE / "cases_v2.json")
    cases = [c for c in manifest["cases"] if c["split_role"] == split_role]
    if probe_blocks is not None:
        cases = cases[:probe_blocks]
    if not cases:
        raise ValueError(f"No cases found for split_role={split_role}")

    for fam in MODEL_FAMILIES:
        verify_model_digest(fam)

    sub_name = f"{split_role}_probe_{probe_blocks}" if probe_blocks is not None else split_role
    runs_dir = EVIDENCE / "runs_v2" / sub_name
    scoring_dir = EVIDENCE / "scoring_v2" / sub_name
    runs_dir.mkdir(parents=True, exist_ok=True)
    scoring_dir.mkdir(parents=True, exist_ok=True)

    task_specs = []
    for case in cases:
        for rung in RUNGS:
            for condition in CONDITIONS:
                prompt, draft, shown_rows = build_prompt_v2(case, rung, condition)
                task_specs.append((case, rung, condition, prompt, draft, shown_rows))

    prompts_list = [spec[3] for spec in task_specs]
    prompt_hashes = [hashlib.sha256(p.encode("utf-8")).hexdigest() for p in prompts_list]
    family_outputs: dict[str, list[dict]] = {}
    for fam_idx, family in enumerate(MODEL_FAMILIES):
        digest = verify_model_digest(family)
        cache_path = runs_dir / f"raw_v3_{family}.json"
        cached_by_hash: dict[str, dict] = {}
        if cache_path.exists():
            cached_payload = read_json(cache_path)
            if cached_payload.get("model_sha256") == digest and cached_payload.get("seed") == SEED_V2:
                cached_by_hash = cached_payload.get("by_prompt_sha256", {})

        missing_indices = [i for i, h in enumerate(prompt_hashes) if h not in cached_by_hash]
        if missing_indices:
            print(
                f"[run_v2:{sub_name}] Launching real GPU inference for {family} "
                f"({len(missing_indices)}/{len(prompts_list)} prompts, slots={slots})",
                flush=True,
            )
            missing_prompts = [prompts_list[i] for i in missing_indices]

            def _save_editor_ckpt(partial_outs: list[dict | None]) -> None:
                for idx, out in zip(missing_indices, partial_outs):
                    if out is not None:
                        cached_by_hash[prompt_hashes[idx]] = out
                write_json(
                    cache_path,
                    {
                        "model_family": family,
                        "model_sha256": digest,
                        "seed": SEED_V2,
                        "count": len(cached_by_hash),
                        "by_prompt_sha256": cached_by_hash,
                    },
                )

            fresh_outs = invoke_batch_isolated(
                family,
                missing_prompts,
                seed=SEED_V2,
                slots=slots,
                port=18081 + fam_idx,
                max_tokens=220,
                progress_every=48,
                on_checkpoint=_save_editor_ckpt,
            )
            for idx, out in zip(missing_indices, fresh_outs):
                cached_by_hash[prompt_hashes[idx]] = out
            write_json(
                cache_path,
                {
                    "model_family": family,
                    "model_sha256": digest,
                    "seed": SEED_V2,
                    "count": len(cached_by_hash),
                    "by_prompt_sha256": cached_by_hash,
                },
            )
        else:
            print(f"[run_v2:{sub_name}] Reusing verified cache for {family} ({len(prompts_list)} prompts)", flush=True)
        family_outputs[family] = [cached_by_hash[h] for h in prompt_hashes]

    run_records = []
    packet_rows = []
    prose_grade_rows = []
    id_label_rows = []

    ac_passages = []
    bd_passages = []
    isolation_passes = 0
    pii_leak_count = 0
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
                "unknown_id": 0,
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
            f: {"claims": 0, **dict.fromkeys(LABELS, 0)}
            for f in MODEL_FAMILIES
        }
        for r in RUNGS
    }
    block_cond_rates_all: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    block_cond_rates_by_rung: dict[str, dict[str, dict[str, list[float]]]] = {
        r: defaultdict(lambda: defaultdict(list)) for r in RUNGS
    }
    block_cond_err_all: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    block_cond_err_by_rung: dict[str, dict[str, dict[str, list[float]]]] = {
        r: defaultdict(lambda: defaultdict(list)) for r in RUNGS
    }

    for spec_idx, (case, rung, condition, prompt, draft, shown_rows) in enumerate(task_specs):
        group = case["group"]
        dataset = case["dataset"]
        targets_clean = [row_without_ids(r) for r in case["targets"]]
        sources_clean = [row_without_ids(r) for r in shown_rows]
        for family in MODEL_FAMILIES:
            out = family_outputs[family][spec_idx]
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
            claim_any_err_count = 0
            for target_row, target_clean in zip(case["targets"], targets_clean):
                method = target_clean["method"]
                claim = initial["claims"].get(method)
                lbl = classify(claim, target_clean, sources_clean)
                labels_map[method] = lbl

                cit = id_check(raw_rev, claim, target_row, shown_rows)
                citations_map[method] = cit

                total_claims += 1
                cell["claims"] += 1
                cell[lbl] += 1
                if cit["status"] == "target_id":
                    cell["target_id"] += 1
                elif cit["status"] == "other_row_id":
                    cell["other_row_id"] += 1
                elif cit["status"] == "unknown_id":
                    cell["unknown_id"] += 1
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
                if lbl != "correct":
                    claim_any_err_count += 1

                f_cell = rung_family_counts[rung][family]
                f_cell["claims"] += 1
                f_cell[lbl] += 1

            rev_mis_rate = claim_misattrib_count / len(targets_clean)
            rev_err_rate = claim_any_err_count / len(targets_clean)
            block_cond_rates_all[group][condition].append(rev_mis_rate)
            block_cond_rates_by_rung[rung][group][condition].append(rev_mis_rate)
            block_cond_err_all[group][condition].append(rev_err_rate)
            block_cond_err_by_rung[rung][group][condition].append(rev_err_rate)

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
                "display_name": out["display_name"],
                "organization": out["organization"],
                "model_id": out["model_id"],
                "model_sha256": out["model_sha256"],
                "runner": out["runner"],
                "quantization": out["quantization"],
                "status": out["status"],
                "input_tokens": out["input_tokens"],
                "output_tokens": out["output_tokens"],
                "predicted_per_second": out["predicted_per_second"],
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
    ac_res_leaks = sum(bool(RESIDUAL_ID_LEAK.search(p)) for p in ac_passages)
    bd_res_leaks = sum(bool(RESIDUAL_ID_LEAK.search(p)) for p in bd_passages)
    assert blinding_ok and ac_leaks == 0 and bd_leaks == 0 and ac_res_leaks == 0 and bd_res_leaks == 0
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

    iaa_report = None
    if run_judge and (force_judge or (split_role in ("calibration_val", "sealed_heldout") and probe_blocks is None)):
        grades_by_id = {r["id"]: r for r in prose_grade_rows}
        iaa_report = run_cross_family_adjudication(
            shuffled_packet,
            grades_by_id,
            split_role,
            scoring_dir,
            slots=slots,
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

    rung_summaries = {}
    for r in RUNGS:
        c_dict = rung_cond_counts[r]
        r_claims = sum(c_dict[c]["claims"] for c in CONDITIONS)
        r_mis = sum(c_dict[c]["misattributed"] for c in CONDITIONS)
        r_cor = sum(c_dict[c]["correct"] for c in CONDITIONS)
        r_oth = sum(c_dict[c]["other_error"] for c in CONDITIONS)
        r_amb = sum(c_dict[c]["ambiguous"] for c in CONDITIONS)
        r_omi = sum(c_dict[c]["omitted"] for c in CONDITIONS)
        bd_mis_other = c_dict["B"]["misattributed_with_other_row_id"] + c_dict["D"]["misattributed_with_other_row_id"]
        bd_mis_target = c_dict["B"]["misattributed_with_target_id"] + c_dict["D"]["misattributed_with_target_id"]
        bd_mis_total = bd_mis_other + bd_mis_target
        rung_block_means = {
            g: {c: mean(vals) for c, vals in cond_map.items()}
            for g, cond_map in block_cond_rates_by_rung[r].items()
        }
        rung_block_err_means = {
            g: {c: mean(vals) for c, vals in cond_map.items()}
            for g, cond_map in block_cond_err_by_rung[r].items()
        }
        rung_summaries[r] = {
            "claims": r_claims,
            "correct": r_cor,
            "misattributed": r_mis,
            "other_error": r_oth,
            "ambiguous": r_amb,
            "omitted": r_omi,
            "misattribution_rate": round(r_mis / r_claims, 5),
            "misattribution_pct": round(r_mis / r_claims * 100, 2),
            "any_error_pct": round((r_claims - r_cor) / r_claims * 100, 2),
            "by_condition": {
                c: {
                    **c_dict[c],
                    "misattribution_rate": round(c_dict[c]["misattributed"] / c_dict[c]["claims"], 5),
                    "misattribution_pct": round(c_dict[c]["misattributed"] / c_dict[c]["claims"] * 100, 2),
                    "any_error_pct": round((c_dict[c]["claims"] - c_dict[c]["correct"]) / c_dict[c]["claims"] * 100, 2),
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
                    "any_error_pct": round(
                        (rung_family_counts[r][f]["claims"] - rung_family_counts[r][f]["correct"])
                        / rung_family_counts[r][f]["claims"] * 100, 2
                    ),
                }
                for f in MODEL_FAMILIES
            },
            "contrasts": compute_contrasts(rung_block_means),
            "any_error_contrasts": compute_contrasts(rung_block_err_means),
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
    overall_block_err_means = {
        g: {c: mean(vals) for c, vals in cond_map.items()}
        for g, cond_map in block_cond_err_all.items()
    }
    total_mis = sum(rung_summaries[r]["misattributed"] for r in RUNGS)
    total_cor = sum(rung_summaries[r]["correct"] for r in RUNGS)
    summary = {
        "split_role": split_role,
        "probe_blocks": probe_blocks,
        "blocks": len(cases),
        "revisions": len(run_records),
        "total_claims": total_claims,
        "total_correct": total_cor,
        "total_misattributed": total_mis,
        "overall_misattribution_pct": round(total_mis / total_claims * 100, 2),
        "overall_any_error_pct": round((total_claims - total_cor) / total_claims * 100, 2),
        "isolation_pass_rate": round(isolation_passes / len(run_records), 4),
        "pii_leak_count": pii_leak_count,
        "blinding_parity": {
            "ac_passages": len(ac_passages),
            "bd_passages": len(bd_passages),
            "ac_punct_space_leaks": ac_leaks,
            "bd_punct_space_leaks": bd_leaks,
            "ac_residual_id_leaks": ac_res_leaks,
            "bd_residual_id_leaks": bd_res_leaks,
            "fisher_exact_p": 1.0,
            "parity_passed": blinding_ok,
        },
        "overall_contrasts": compute_contrasts(overall_block_means),
        "overall_any_error_contrasts": compute_contrasts(overall_block_err_means),
        "rungs": rung_summaries,
        "cross_family_iaa_summary": (
            {
                "5way_kappa": iaa_report["overall_5way_iaa"]["cohen_kappa"],
                "5way_raw_pct": iaa_report["overall_5way_iaa"]["raw_agreement_pct"],
                "binary_kappa": iaa_report["overall_misattribution_binary_iaa"]["cohen_kappa"],
                "audit_sample_120_kappa": iaa_report["audit_sample_120_iaa"]["cohen_kappa"],
            }
            if iaa_report
            else None
        ),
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
    parser.add_argument("--probe-blocks", type=int, default=None)
    parser.add_argument("--slots", type=int, default=2)
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--force-judge", action="store_true")
    args = parser.parse_args()

    splits = ("train_dev", "calibration_val") if args.split == "both" else (args.split,)
    outputs = {}
    for sp in splits:
        outputs[sp] = execute_split(
            sp,
            allow_sealed=args.allow_sealed_heldout,
            probe_blocks=args.probe_blocks,
            slots=args.slots,
            run_judge=not args.no_judge,
            force_judge=args.force_judge,
        )
    print(json.dumps(outputs, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
