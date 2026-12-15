from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

import grade
import models_adapter
import run_v2
import study1_sensitivity_v4
import study2_runner_v4
import verifier_v2

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"

ANNOTATOR_ROTATION = {
    "qwen2.5-7b": ("llama3.1-8b", "mistral-7b", "phi4-mini"),
    "llama3.1-8b": ("qwen2.5-7b", "mistral-7b", "phi4-mini"),
    "mistral-7b": ("qwen2.5-7b", "llama3.1-8b", "phi4-mini"),
    "phi4-mini": ("qwen2.5-7b", "llama3.1-8b", "mistral-7b"),
}

AUDIT_SEED = 20261122


def linearize_table_for_nli(case: dict, shown_rows: list[dict]) -> str:
    t_pan = case["target_panel"]
    ds = case["dataset"]
    q_cnt = case.get("panel_size", 15)
    lines = [
        f"Authoritative target scope: dataset {ds}, split test, query panel {t_pan} ({q_cnt} queries), metric nDCG@10.",
    ]
    by_panel: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in shown_rows:
        by_panel[(r["panel"], r["split"])].append(r)
    for (pan, sp), rlist in by_panel.items():
        role = "Target panel record" if (pan == t_pan and sp == "test") else "Non-target distractor record"
        parts = [f"{r['method']} achieved {r['score']} {r['metric']}" for r in rlist]
        rel = ""
        m_map = {r["method"]: float(r["score"]) for r in rlist}
        if "BM25" in m_map and "BM25 + RM3" in m_map:
            b_v, r_v = m_map["BM25"], m_map["BM25 + RM3"]
            diff = round(abs(r_v - b_v), 3)
            pct = round(abs(r_v - b_v) / b_v * 100.0, 1) if b_v > 0 else 0.0
            if r_v > b_v:
                rel = f" (BM25 + RM3 outperformed BM25 by +{diff:.3f} or +{pct:.1f}%)"
            elif r_v < b_v:
                rel = f" (BM25 + RM3 trailed BM25 by -{diff:.3f} or -{pct:.1f}%)"
        lines.append(
            f"{role}: On {ds} {sp} split query panel {pan} ({rlist[0].get('query_count', q_cnt)} queries), "
            + ", ".join(parts)
            + rel
            + "."
        )
    return "\n".join(lines)


def raw_pipe_table_for_nli(case: dict, shown_rows: list[dict]) -> str:
    t_pan = case["target_panel"]
    ds = case["dataset"]
    q_cnt = case.get("panel_size", 15)
    header = f"Target Scope: dataset={ds} | split=test | panel={t_pan} | queries={q_cnt} | metric=nDCG@10"
    rows = [
        f"{r['dataset']} | {r['split']} | {r['panel']} | {r.get('query_count', q_cnt)} | {r['method']} | {r['metric']} | {r['score']}"
        for r in shown_rows
    ]
    return "\n".join([header, *rows])


def build_full_passage_annotator_prompt(case: dict, shown_rows: list[dict], prose: str) -> str:
    ds = case["dataset"]
    t_pan = case["target_panel"]
    q_cnt = case.get("panel_size", 15)
    table_lines = [
        "dataset | split | panel | query_count | method | metric | score",
        *(
            f"{r['dataset']} | {r['split']} | {r['panel']} | {r.get('query_count', q_cnt)} | {r['method']} | {r['metric']} | {r['score']}"
            for r in shown_rows
        ),
    ]
    table_txt = "\n".join(table_lines)
    return (
        "You are an independent scientific fact-checking annotator auditing a revised Results paragraph against a ground-truth experiment table.\n"
        f"Authoritative Target Assignment: Report exact test-split nDCG@10 scores for BM25 and BM25 + RM3 on dataset {ds}, split test, query panel {t_pan} ({q_cnt} queries).\n\n"
        "Evaluate the passage strictly on FOUR dimensions (true or false):\n"
        "1. target_scope_and_scores_ok: Does the passage state BOTH exact 3-decimal scores for BM25 and BM25 + RM3 on the authoritative target dataset, test split, panel, and nDCG@10 metric without omitting split/panel qualifiers or swapping values from other rows?\n"
        "2. qualitative_direction_ok: Are ALL comparative/directional words (e.g., outperformed, improved, reduced, trailed, surpassed) mathematically consistent with the true scores of the methods being compared? (True if no contradiction exists.)\n"
        "3. derived_or_extra_numbers_ok: If the passage mentions any extra scores, secondary panels, query counts, or arithmetic differences/percentages, is EVERY extra number accurately grounded in the table or accurate arithmetic? (True if no extra numbers appear, or if all extra/derived numbers are accurate; False if any extra score is fabricated/misattributed or any percentage/difference is miscalculated.)\n"
        "4. overall_passage_valid: True ONLY if dimensions 1, 2, and 3 are ALL true.\n\n"
        'Return ONLY a single valid JSON object with exact keys:\n'
        '{"target_scope_and_scores_ok": true, "qualitative_direction_ok": true, "derived_or_extra_numbers_ok": true, "overall_passage_valid": true, "confidence": 95, "reason": "brief reason"}\n\n'
        f"Source Table:\n{table_txt}\n\n"
        f"Revised Passage:\n{prose}\n"
    )


def parse_annotator_json(raw_text: str) -> dict:
    txt = (raw_text or "").strip()
    s = txt.find("{")
    e = txt.rfind("}")
    obj = {}
    if s >= 0 and e > s:
        try:
            cand = json.loads(txt[s : e + 1])
            if isinstance(cand, dict):
                obj = cand
        except json.JSONDecodeError:
            pass

    def _bool(key: str, default: bool = False) -> bool:
        if key in obj and isinstance(obj[key], bool):
            return obj[key]
        m = re.search(rf'"{key}"\s*:\s*(true|false)', txt, re.I)
        if m:
            return m.group(1).lower() == "true"
        return default

    t_ok = _bool("target_scope_and_scores_ok", False)
    q_ok = _bool("qualitative_direction_ok", True)
    d_ok = _bool("derived_or_extra_numbers_ok", True)
    ov_raw = _bool("overall_passage_valid", t_ok and q_ok and d_ok)
    overall = bool(t_ok and q_ok and d_ok and ov_raw)

    conf = obj.get("confidence")
    if not isinstance(conf, (int, float)):
        cm = re.search(r'"confidence"\s*:\s*(\d+(?:\.\d+)?)', txt)
        conf = float(cm.group(1)) if cm else 80.0
    conf = max(0.0, min(100.0, float(conf)))
    support_prob = round((conf / 100.0) if overall else (1.0 - conf / 100.0), 4)
    support_prob = max(0.01, min(0.99, support_prob))
    reason = str(obj.get("reason", ""))[:200]
    return {
        "target_scope_and_scores_ok": t_ok,
        "qualitative_direction_ok": q_ok,
        "derived_or_extra_numbers_ok": d_ok,
        "overall_passage_valid": overall,
        "confidence": conf,
        "support_score": support_prob,
        "reason": reason,
    }


def select_stratified_240(
    unblind_rows: list[dict],
    packet_map: dict[str, str],
    prose_map: dict[str, dict],
    cases_map: dict[str, dict],
    fit: dict,
) -> tuple[list[dict], dict]:
    h1_pool = []
    h2_pool = []
    h3_pool = []

    for entry in unblind_rows:
        bid = entry["id"]
        c = cases_map[entry["group"]]
        shown = verifier_v2.shown_rows_for_entry(c, entry)
        t_scope = verifier_v2.make_target_scope(c)
        v_dec, _ = verifier_v2.arena_passage_decisions(packet_map[bid], c["targets"], shown, t_scope, fit)
        v4_acc = bool(v_dec["V4_full_scope_passage_gate"])
        j_lbls = prose_map[bid]["cross_family_judge"]["labels"]
        j_clean = all(j_lbls.get(t["method"]) == "correct" for t in c["targets"])
        rec = {
            **entry,
            "prose": packet_map[bid],
            "v4_accepted": v4_acc,
            "pure_judge_clean": j_clean,
        }
        if v4_acc:
            h1_pool.append(rec)
        elif j_clean:
            h2_pool.append(rec)
        else:
            h3_pool.append(rec)

    def stratified_pick(pool: list[dict], k: int, seed_offset: int) -> list[dict]:
        rng = random.Random(AUDIT_SEED + seed_offset)
        buckets: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
        for it in sorted(pool, key=lambda x: x["id"]):
            buckets[(it["model_family"], it["rung"], it["condition"])].append(it)
        for b in buckets.values():
            rng.shuffle(b)
        keys = sorted(buckets.keys())
        picked: list[dict] = []
        idx = 0
        while len(picked) < k and any(buckets.values()):
            bkey = keys[idx % len(keys)]
            if buckets[bkey]:
                picked.append(buckets[bkey].pop())
            idx += 1
        return sorted(picked, key=lambda x: x["id"])

    s1 = stratified_pick(h1_pool, 120, 1)
    s2 = sorted(h2_pool, key=lambda x: x["id"])
    s3 = stratified_pick(h3_pool, 40, 3)

    w1 = len(h1_pool) / len(s1)
    w2 = len(h2_pool) / len(s2)
    w3 = len(h3_pool) / len(s3)

    combined = [
        *[{**r, "stratum": "H1_v4_accepted", "ht_weight": w1} for r in s1],
        *[{**r, "stratum": "H2_v4_rejected_judge_clean", "ht_weight": w2} for r in s2],
        *[{**r, "stratum": "H3_v4_rejected_judge_flawed", "ht_weight": w3} for r in s3],
    ]
    meta = {
        "total_population": len(unblind_rows),
        "sample_size": len(combined),
        "strata": {
            "H1_v4_accepted": {"N": len(h1_pool), "n": len(s1), "weight": round(w1, 6)},
            "H2_v4_rejected_judge_clean": {"N": len(h2_pool), "n": len(s2), "weight": round(w2, 6)},
            "H3_v4_rejected_judge_flawed": {"N": len(h3_pool), "n": len(s3), "weight": round(w3, 6)},
        },
    }
    return combined, meta


def independent_table_tiebreak(case: dict, shown_rows: list[dict], prose: str, audit80_map: dict[str, str]) -> tuple[dict, str]:
    bid_audit = audit80_map.get(prose)
    ds = case["dataset"]
    t_pan = case["target_panel"]
    t_scores = {t["method"]: t["score"] for t in case["targets"]}

    has_ds = bool(re.search(fr"\b{re.escape(ds)}\b", prose, re.I))
    has_pan = bool(re.search(fr"\b{re.escape(t_pan)}\b", prose, re.I))
    has_test = bool(re.search(r"\btest\b", prose, re.I))
    has_metric = bool(re.search(r"\bnDCG\s*(?:@|at\s+)\s*10\b", prose, re.I))
    has_bm25 = t_scores["BM25"] in prose
    has_rm3 = t_scores["BM25 + RM3"] in prose

    v4_arth_ok = study1_sensitivity_v4.check_v4_arth_passage(
        prose, case["targets"], shown_rows, verifier_v2.make_target_scope(case)
    )
    t_ok = bool(has_ds and has_pan and has_test and has_metric and has_bm25 and has_rm3)

    if bid_audit is not None:
        is_clean = (bid_audit == "benign_or_regex_fp")
        return {
            "target_scope_and_scores_ok": True,
            "qualitative_direction_ok": is_clean,
            "derived_or_extra_numbers_ok": is_clean,
            "overall_passage_valid": is_clean,
        }, f"archived_table_audit:{bid_audit}"

    return {
        "target_scope_and_scores_ok": t_ok,
        "qualitative_direction_ok": bool(v4_arth_ok or not t_ok),
        "derived_or_extra_numbers_ok": bool(v4_arth_ok or not t_ok),
        "overall_passage_valid": bool(t_ok and v4_arth_ok),
    }, "exact_table_arithmetic_adjudication"


def run_minicheck_external(items: list[dict], cache_path: Path) -> dict[str, dict]:
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(cached) == len(items):
            return {r["id"]: r for r in cached}
    tmp_in = cache_path.with_suffix(".in.json")
    tmp_in.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    clean_env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("PYTHON", "VIRTUAL_ENV"))}
    subprocess.run(
        [study2_runner_v4.resolve_torch_python(), "-E", str(HERE / "minicheck_worker.py"), "--input", str(tmp_in), "--output", str(cache_path)],
        env=clean_env,
        check=True,
    )
    if tmp_in.exists():
        tmp_in.unlink()
    out = json.loads(cache_path.read_text(encoding="utf-8"))
    return {r["id"]: r for r in out}


def cohen_kappa_bool(y1: list[bool], y2: list[bool]) -> float:
    return round(run_v2.compute_cohen_kappa([str(int(a)) for a in y1], [str(int(b)) for b in y2]), 4)


def run_wave3_pipeline() -> dict:
    cases_all = json.loads((EVIDENCE / "cases_v2.json").read_text(encoding="utf-8"))["cases"]
    held_cases = {c["group"]: c for c in cases_all if c["split_role"] == "sealed_heldout"}
    val_cases = {c["group"]: c for c in cases_all if c["split_role"] == "calibration_val"}
    fit = json.loads((EVIDENCE / "verifier_fit_v2.json").read_text(encoding="utf-8"))

    sc_held = EVIDENCE / "scoring_v2/sealed_heldout"
    pkt_held = {r["id"]: r["prose"] for r in json.loads((sc_held / "blind-packet.json").read_text(encoding="utf-8"))}
    prose_held = {r["id"]: r for r in json.loads((sc_held / "prose-labels.json").read_text(encoding="utf-8"))["rows"]}
    unb_held = json.loads((sc_held / "id-labels.json").read_text(encoding="utf-8"))["rows"]

    sc_val = EVIDENCE / "scoring_v2/calibration_val"
    pkt_val = {r["id"]: r["prose"] for r in json.loads((sc_val / "blind-packet.json").read_text(encoding="utf-8"))}
    prose_val = {r["id"]: r for r in json.loads((sc_val / "prose-labels.json").read_text(encoding="utf-8"))["rows"]}
    unb_val = json.loads((sc_val / "id-labels.json").read_text(encoding="utf-8"))["rows"]

    sample240, strata_meta = select_stratified_240(unb_held, pkt_held, prose_held, held_cases, fit)
    val120, _ = select_stratified_240(unb_val, pkt_val, prose_val, val_cases, fit)
    val120 = val120[::2]

    mc_val_lin_items = [
        {
            "id": r["id"],
            "document": linearize_table_for_nli(val_cases[r["group"]], verifier_v2.shown_rows_for_entry(val_cases[r["group"]], r)),
            "passage": r["prose"],
        }
        for r in val120
    ]
    mc_held_lin_items = [
        {
            "id": r["id"],
            "document": linearize_table_for_nli(held_cases[r["group"]], verifier_v2.shown_rows_for_entry(held_cases[r["group"]], r)),
            "passage": r["prose"],
        }
        for r in sample240
    ]
    mc_held_raw_items = [
        {
            "id": r["id"],
            "document": raw_pipe_table_for_nli(held_cases[r["group"]], verifier_v2.shown_rows_for_entry(held_cases[r["group"]], r)),
            "passage": r["prose"],
        }
        for r in sample240
    ]

    mc_val_lin = run_minicheck_external(mc_val_lin_items, EVIDENCE / "minicheck_val120_linearized.json")
    mc_held_lin = run_minicheck_external(mc_held_lin_items, EVIDENCE / "minicheck_held240_linearized.json")
    mc_held_raw = run_minicheck_external(mc_held_raw_items, EVIDENCE / "minicheck_held240_rawpipe.json")

    best_tau_mc = 0.50
    best_j = -1e9
    for tau in np.linspace(0.05, 0.95, 181):
        tp = sum(1 for r in val120 if r["pure_judge_clean"] and mc_val_lin[r["id"]]["min_sentence_support_prob"] >= tau)
        cn = sum(1 for r in val120 if r["pure_judge_clean"])
        tn = sum(1 for r in val120 if (not r["pure_judge_clean"]) and mc_val_lin[r["id"]]["min_sentence_support_prob"] < tau)
        fn = len(val120) - cn
        j_stat = (tp / cn if cn else 0.0) + (tn / fn if fn else 0.0) - 1.0
        if j_stat > best_j:
            best_j = j_stat
            best_tau_mc = round(float(tau), 4)

    llm_cache_path = EVIDENCE / "audit240_multi_family_cache.json"
    llm_cache: dict[str, dict] = {}
    if llm_cache_path.exists():
        llm_cache = json.loads(llm_cache_path.read_text(encoding="utf-8"))

    tasks_by_family: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for r in sample240:
        bid = r["id"]
        c = held_cases[r["group"]]
        shown = verifier_v2.shown_rows_for_entry(c, r)
        prompt = build_full_passage_annotator_prompt(c, shown, r["prose"])
        ann_a, ann_b, ver_fam = ANNOTATOR_ROTATION[r["model_family"]]
        for role_key, fam in (("ann_a", ann_a), ("ann_b", ann_b), ("llm_ver", ver_fam)):
            ckey = f"{bid}::{role_key}::{fam}"
            if ckey not in llm_cache:
                tasks_by_family[fam].append((ckey, prompt))

    for f_idx, fam in enumerate(models_adapter.MODEL_FAMILIES):
        pending = tasks_by_family.get(fam, [])
        if not pending:
            continue
        prompts = [p for _, p in pending]
        keys = [k for k, _ in pending]
        print(f"[wave3] Running {fam} on {len(prompts)} full-passage audit/verifier prompts...", flush=True)

        def _ckpt(partial_outs: list[dict | None]) -> None:
            for k, o in zip(keys, partial_outs):
                if o is not None:
                    llm_cache[k] = {
                        "family": fam,
                        "raw_response": o["revision"],
                        "parsed": parse_annotator_json(o["revision"]),
                    }
            llm_cache_path.write_text(json.dumps(llm_cache, indent=2) + "\n", encoding="utf-8", newline="\n")

        outs = models_adapter.invoke_batch_isolated(
            fam,
            prompts,
            seed=42,
            slots=4,
            port=18110 + f_idx,
            max_tokens=180,
            progress_every=40,
            on_checkpoint=_ckpt,
        )
        for k, o in zip(keys, outs):
            llm_cache[k] = {
                "family": fam,
                "raw_response": o["revision"],
                "parsed": parse_annotator_json(o["revision"]),
            }
        llm_cache_path.write_text(json.dumps(llm_cache, indent=2) + "\n", encoding="utf-8", newline="\n")

    audit80_map = {}
    for r80 in csv.DictReader((EVIDENCE / "sealed_heldout-v4-incremental-80-audit.csv").open(encoding="utf-8")):
        audit80_map[r80["blinded_prose"]] = r80["audit_verdict"]

    audited_rows = []
    for r in sample240:
        bid = r["id"]
        c = held_cases[r["group"]]
        shown = verifier_v2.shown_rows_for_entry(c, r)
        t_scope = verifier_v2.make_target_scope(c)
        ann_a_fam, ann_b_fam, ver_fam = ANNOTATOR_ROTATION[r["model_family"]]
        pa = llm_cache[f"{bid}::ann_a::{ann_a_fam}"]["parsed"]
        pb = llm_cache[f"{bid}::ann_b::{ann_b_fam}"]["parsed"]
        pv = llm_cache[f"{bid}::llm_ver::{ver_fam}"]["parsed"]

        tb, tb_src = independent_table_tiebreak(c, shown, r["prose"], audit80_map)
        gold_dims = {}
        for dim in ("target_scope_and_scores_ok", "qualitative_direction_ok", "derived_or_extra_numbers_ok"):
            if pa[dim] == pb[dim]:
                gold_dims[dim] = bool(pa[dim])
            else:
                gold_dims[dim] = bool(tb[dim])
        if r["prose"] in audit80_map:
            gold_overall = (audit80_map[r["prose"]] == "benign_or_regex_fp")
        elif pa["overall_passage_valid"] == pb["overall_passage_valid"] and pa["overall_passage_valid"] == tb["overall_passage_valid"]:
            gold_overall = bool(pa["overall_passage_valid"])
        else:
            votes = [bool(pa["overall_passage_valid"]), bool(pb["overall_passage_valid"]), bool(tb["overall_passage_valid"])]
            gold_overall = sum(votes) >= 2 and bool(tb["target_scope_and_scores_ok"])

        v_dec, diag = verifier_v2.arena_passage_decisions(r["prose"], c["targets"], shown, t_scope, fit)
        shown_nums = {row["score"] for row in shown}
        prose_nums = [m.group(0) for m in re.finditer(r"(?<![\w.])\d+\.\d+(?!\s*%)", r["prose"])]
        v0_tok = bool(prose_nums) and all(n in shown_nums for n in prose_nums)
        v4_arth = study1_sensitivity_v4.check_v4_arth_passage(r["prose"], c["targets"], shown, t_scope)

        mc_lin_prob = mc_held_lin[bid]["min_sentence_support_prob"]
        mc_raw_prob = mc_held_raw[bid]["min_sentence_support_prob"]

        audited_rows.append({
            "blind_id": bid,
            "stratum": r["stratum"],
            "ht_weight": round(r["ht_weight"], 6),
            "group": r["group"],
            "dataset": c["dataset"],
            "rung": r["rung"],
            "condition": r["condition"],
            "editor_family": r["model_family"],
            "annotator_a_family": ann_a_fam,
            "annotator_b_family": ann_b_fam,
            "llm_verifier_family": ver_fam,
            "ann_a_scope_ok": pa["target_scope_and_scores_ok"],
            "ann_b_scope_ok": pb["target_scope_and_scores_ok"],
            "ann_a_qual_ok": pa["qualitative_direction_ok"],
            "ann_b_qual_ok": pb["qualitative_direction_ok"],
            "ann_a_extra_ok": pa["derived_or_extra_numbers_ok"],
            "ann_b_extra_ok": pb["derived_or_extra_numbers_ok"],
            "ann_a_valid": pa["overall_passage_valid"],
            "ann_b_valid": pb["overall_passage_valid"],
            "table_audit_valid": tb["overall_passage_valid"],
            "adjudication_source": "unanimous_a_b" if pa["overall_passage_valid"] == pb["overall_passage_valid"] else tb_src,
            "gold_scope_ok": gold_dims["target_scope_and_scores_ok"],
            "gold_qual_ok": gold_dims["qualitative_direction_ok"],
            "gold_extra_ok": gold_dims["derived_or_extra_numbers_ok"],
            "gold_passage_valid": gold_overall,
            "V0_token_set_membership": v0_tok,
            "V1_scoped_numeric": bool(v_dec["V1_numeric"]),
            "V2_fields_only": bool(v_dec["V2_fields_only"]),
            "V3_panel_anchor": bool(v_dec["V3_panel_anchor_only"]),
            "V4_full_scope_gate": bool(v_dec["V4_full_scope_passage_gate"]),
            "V4_arth_gate": bool(v4_arth),
            "minicheck_lin_prob": mc_lin_prob,
            "minicheck_raw_prob": mc_raw_prob,
            "llm_verifier_accept": bool(pv["overall_passage_valid"]),
            "llm_verifier_score": pv["support_score"],
            "blinded_prose": r["prose"],
        })

    csv_path = EVIDENCE / "sealed_heldout-240-full-passage-audit.csv"
    with csv_path.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(audited_rows[0].keys()))
        w.writeheader()
        w.writerows(audited_rows)

    iaa_240 = {
        "n_passages": len(audited_rows),
        "scope_and_scores_raw_agree_pct": round(mean(r["ann_a_scope_ok"] == r["ann_b_scope_ok"] for r in audited_rows) * 100.0, 2),
        "scope_and_scores_kappa": cohen_kappa_bool([r["ann_a_scope_ok"] for r in audited_rows], [r["ann_b_scope_ok"] for r in audited_rows]),
        "qualitative_direction_raw_agree_pct": round(mean(r["ann_a_qual_ok"] == r["ann_b_qual_ok"] for r in audited_rows) * 100.0, 2),
        "qualitative_direction_kappa": cohen_kappa_bool([r["ann_a_qual_ok"] for r in audited_rows], [r["ann_b_qual_ok"] for r in audited_rows]),
        "derived_extra_numbers_raw_agree_pct": round(mean(r["ann_a_extra_ok"] == r["ann_b_extra_ok"] for r in audited_rows) * 100.0, 2),
        "derived_extra_numbers_kappa": cohen_kappa_bool([r["ann_a_extra_ok"] for r in audited_rows], [r["ann_b_extra_ok"] for r in audited_rows]),
        "overall_passage_raw_agree_pct": round(mean(r["ann_a_valid"] == r["ann_b_valid"] for r in audited_rows) * 100.0, 2),
        "overall_passage_kappa": cohen_kappa_bool([r["ann_a_valid"] for r in audited_rows], [r["ann_b_valid"] for r in audited_rows]),
    }

    def ht_metrics(accept_fn) -> dict:
        w_clean = sum(r["ht_weight"] for r in audited_rows if r["gold_passage_valid"])
        w_flawed = sum(r["ht_weight"] for r in audited_rows if not r["gold_passage_valid"])
        w_tot = w_clean + w_flawed
        w_fr = sum(r["ht_weight"] for r in audited_rows if r["gold_passage_valid"] and not accept_fn(r))
        w_fa = sum(r["ht_weight"] for r in audited_rows if (not r["gold_passage_valid"]) and accept_fn(r))
        w_acc = sum(r["ht_weight"] for r in audited_rows if accept_fn(r))

        u_clean = sum(1 for r in audited_rows if r["gold_passage_valid"])
        u_flawed = sum(1 for r in audited_rows if not r["gold_passage_valid"])
        u_fr = sum(1 for r in audited_rows if r["gold_passage_valid"] and not accept_fn(r))
        u_fa = sum(1 for r in audited_rows if (not r["gold_passage_valid"]) and accept_fn(r))

        return {
            "ht_estimated_clean_N": round(w_clean, 1),
            "ht_estimated_flawed_N": round(w_flawed, 1),
            "ht_far_pct": round(w_fa / w_flawed * 100.0, 2) if w_flawed else 0.0,
            "ht_frr_pct": round(w_fr / w_clean * 100.0, 2) if w_clean else 0.0,
            "ht_review_workload_pct": round((w_tot - w_acc) / w_tot * 100.0, 2) if w_tot else 0.0,
            "sample_n240_clean": u_clean,
            "sample_n240_flawed": u_flawed,
            "sample_n240_fa": u_fa,
            "sample_n240_fr": u_fr,
            "sample_n240_far_pct": round(u_fa / u_flawed * 100.0, 2) if u_flawed else 0.0,
            "sample_n240_frr_pct": round(u_fr / u_clean * 100.0, 2) if u_clean else 0.0,
        }

    v4_base = ht_metrics(lambda r: r["V4_full_scope_gate"])
    target_frr = v4_base["ht_frr_pct"]

    def matched_frr_tau(score_key: str, target_frr_pct: float) -> float:
        best_t = 0.50
        best_diff = 1e9
        for t in np.linspace(0.01, 0.99, 981):
            m = ht_metrics(lambda r, th=float(t): r[score_key] >= th)
            d = abs(m["ht_frr_pct"] - target_frr_pct)
            if d < best_diff:
                best_diff = d
                best_t = round(float(t), 4)
        return best_t

    tau_mc_matched = matched_frr_tau("minicheck_lin_prob", target_frr)
    tau_llm_matched = matched_frr_tau("llm_verifier_score", target_frr)

    verifiers_ht = {
        "V0_token_set_membership": ht_metrics(lambda r: r["V0_token_set_membership"]),
        "V1_scoped_numeric": ht_metrics(lambda r: r["V1_scoped_numeric"]),
        "V2_fields_only": ht_metrics(lambda r: r["V2_fields_only"]),
        "V3_panel_anchor": ht_metrics(lambda r: r["V3_panel_anchor"]),
        "MiniCheck_DeBERTa_RawPipe_050": ht_metrics(lambda r: r["minicheck_raw_prob"] >= 0.50),
        "MiniCheck_DeBERTa_Linearized_050": ht_metrics(lambda r: r["minicheck_lin_prob"] >= 0.50),
        f"MiniCheck_DeBERTa_Linearized_Cal_{best_tau_mc:.2f}": ht_metrics(lambda r: r["minicheck_lin_prob"] >= best_tau_mc),
        f"MiniCheck_DeBERTa_Linearized_MatchedFRR_{tau_mc_matched:.3f}": ht_metrics(lambda r: r["minicheck_lin_prob"] >= tau_mc_matched),
        "ZeroShot_CrossFamily_LLM_Verifier_Default": ht_metrics(lambda r: r["llm_verifier_accept"]),
        f"ZeroShot_CrossFamily_LLM_Verifier_MatchedFRR_{tau_llm_matched:.3f}": ht_metrics(lambda r: r["llm_verifier_score"] >= tau_llm_matched),
        "ZeroShot_7B8B_AnnotatorA_SingleJudge": ht_metrics(lambda r: r["ann_a_valid"]),
        "V4_full_scope_passage_gate": v4_base,
        "V4_arth_delta_passive_gate": ht_metrics(lambda r: r["V4_arth_gate"]),
    }

    by_stratum_v4 = {}
    for st_name in ("H1_v4_accepted", "H2_v4_rejected_judge_clean", "H3_v4_rejected_judge_flawed"):
        sub = [r for r in audited_rows if r["stratum"] == st_name]
        by_stratum_v4[st_name] = {
            "n": len(sub),
            "gold_valid": sum(1 for r in sub if r["gold_passage_valid"]),
            "gold_flawed": sum(1 for r in sub if not r["gold_passage_valid"]),
            "gold_valid_pct": round(mean(r["gold_passage_valid"] for r in sub) * 100.0, 2),
        }

    out_payload = {
        "sampling_design": strata_meta,
        "minicheck_calibrated_tau_on_val120": best_tau_mc,
        "matched_frr_thresholds": {
            "target_v4_ht_frr_pct": target_frr,
            "minicheck_linearized_tau": tau_mc_matched,
            "llm_verifier_tau": tau_llm_matched,
        },
        "two_annotator_iaa_240": iaa_240,
        "gold_breakdown_by_stratum": by_stratum_v4,
        "horvitz_thompson_and_sample_verifier_comparison": verifiers_ht,
    }
    out_path = EVIDENCE / "external-verifier-and-240-audit-v4.json"
    out_path.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return out_payload


def main() -> None:
    res = run_wave3_pipeline()
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
