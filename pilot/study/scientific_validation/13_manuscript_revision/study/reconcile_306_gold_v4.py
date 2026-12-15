from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import cohen_kappa_score

import grade
import study1_sensitivity_v4
import verifier_v2

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
GOLD_V5_DIR = EVIDENCE / "gold_v5"

ROTATION = {
    "qwen2.5-7b": ("llama3.1-8b", "mistral-7b", "phi4-mini"),
    "llama3.1-8b": ("qwen2.5-7b", "mistral-7b", "phi4-mini"),
    "mistral-7b": ("qwen2.5-7b", "llama3.1-8b", "phi4-mini"),
    "phi4-mini": ("qwen2.5-7b", "llama3.1-8b", "mistral-7b"),
}

STRATUM_ORDER = {
    "H1_v4_accepted": 0,
    "H2_v4_rejected_judge_clean": 1,
    "H3_v4_rejected_judge_flawed": 2,
}

BOOT_SEED = 20261124
BOOT_RESAMPLES = 10000


def parse_annotator_json_fixed(raw_text: str) -> dict:
    cleaned = (raw_text or "").strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.S)
    blob = m.group(0) if m else cleaned
    try:
        obj = json.loads(blob)
    except json.JSONDecodeError:
        obj = None

    if isinstance(obj, dict):
        overall = bool(obj.get("overall_passage_valid", False))
        raw_conf = obj.get("confidence", 80 if overall else 20)
        try:
            conf = max(0.0, min(100.0, float(raw_conf)))
        except (TypeError, ValueError):
            conf = 80.0 if overall else 20.0
        if overall:
            prob = max(0.50, min(0.99, round(conf / 100.0, 4))) if conf >= 50.0 else round(0.50 + conf / 200.0, 4)
        else:
            if conf <= 50.0:
                prob = max(0.01, min(0.49, round(conf / 100.0, 4)))
            else:
                prob = max(0.01, min(0.49, round(1.0 - conf / 100.0, 4)))
        return {
            "parse_ok": True,
            "target_scope_and_scores_ok": bool(obj.get("target_scope_and_scores_ok", overall)),
            "qualitative_direction_ok": bool(obj.get("qualitative_direction_ok", overall)),
            "factual_extra_numbers_ok": bool(obj.get("factual_extra_numbers_ok", overall)),
            "overall_passage_valid": overall,
            "confidence": conf,
            "support_score": prob,
        }

    low = cleaned.lower()
    overall = '"overall_passage_valid": true' in low or '"overall_passage_valid":true' in low
    return {
        "parse_ok": False,
        "target_scope_and_scores_ok": overall,
        "qualitative_direction_ok": overall,
        "factual_extra_numbers_ok": overall,
        "overall_passage_valid": overall,
        "confidence": 75.0 if overall else 10.0,
        "support_score": 0.75 if overall else 0.05,
    }


def classify_stratum(v4_accepted: bool, pure_judge_clean: bool) -> str:
    if v4_accepted:
        return "H1_v4_accepted"
    if pure_judge_clean:
        return "H2_v4_rejected_judge_clean"
    return "H3_v4_rejected_judge_flawed"


def make_cell_id(stratum: str, family: str, rung: str, condition: str) -> str:
    return f"{stratum}|{family}|{rung}|{condition}"


def kap_pair(y1_list: list[int], y2_list: list[int]) -> tuple[float, float]:
    agree_pct = round(sum(a == b for a, b in zip(y1_list, y2_list)) / len(y1_list) * 100.0, 2)
    if len(set(y1_list) | set(y2_list)) <= 1:
        return (1.0 if y1_list == y2_list else 0.0), agree_pct
    return round(float(cohen_kappa_score(y1_list, y2_list)), 4), agree_pct


def kish_ess(weights: list[float]) -> float:
    if not weights:
        return 0.0
    arr = np.asarray(weights, dtype=np.float64)
    denom = float(np.sum(arr ** 2))
    return round(float((np.sum(arr) ** 2) / denom), 2) if denom > 0 else 0.0


def clopper_pearson_ci95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    ci = stats.binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
    return [round(ci.low * 100.0, 2), round(ci.high * 100.0, 2)]


def imbens_manski_ci95(lo_pct: float, hi_pct: float, se_lo_pct: float, se_hi_pct: float, alpha: float = 0.05) -> list[float]:
    delta = max(0.0, hi_pct - lo_pct)
    se_max = max(se_lo_pct, se_hi_pct, 1e-9)
    lo_c, hi_c = 1.6448536, 1.959964
    for _ in range(40):
        mid = 0.5 * (lo_c + hi_c)
        cov = float(stats.norm.cdf(mid + delta / se_max) - stats.norm.cdf(-mid))
        if cov < 1.0 - alpha:
            lo_c = mid
        else:
            hi_c = mid
    c_im = 0.5 * (lo_c + hi_c)
    return [round(max(0.0, lo_pct - c_im * se_lo_pct), 2), round(min(100.0, hi_pct + c_im * se_hi_pct), 2)]


def unweighted_eval(rows: list[dict], accept_fn, gold_key: str = "gold_passage_valid") -> dict:
    clean = sum(1 for r in rows if r[gold_key])
    flawed = len(rows) - clean
    fr = sum(1 for r in rows if r[gold_key] and not accept_fn(r))
    fa = sum(1 for r in rows if (not r[gold_key]) and accept_fn(r))
    acc = sum(1 for r in rows if accept_fn(r))
    return {
        "n": len(rows),
        "clean": clean,
        "flawed": flawed,
        "fa": fa,
        "fr": fr,
        "far_pct": round(fa / flawed * 100.0, 2) if flawed else 0.0,
        "frr_pct": round(fr / clean * 100.0, 2) if clean else 0.0,
        "far_cp95_pct": clopper_pearson_ci95(fa, flawed),
        "frr_cp95_pct": clopper_pearson_ci95(fr, clean),
        "far_exact_pct": (fa / flawed * 100.0) if flawed else 0.0,
        "frr_exact_pct": (fr / clean * 100.0) if clean else 0.0,
        "review_workload_pct": round((len(rows) - acc) / len(rows) * 100.0, 2) if rows else 0.0,
    }


def build_wolter_variance_structure(
    rows_361: list[dict],
    pop_cells: dict[str, int],
    sample_cells: dict[str, int],
) -> tuple[dict, callable]:
    rows_by_cell: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(rows_361):
        rows_by_cell[r["cell_id"]].append(idx)

    h12_cells: list[tuple[str, int, int, list[int]]] = []
    h3_groups_cells: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    singleton_cells: list[dict] = []
    certainty_cells: list[str] = []

    for cid in sorted(pop_cells.keys()):
        n_pop = pop_cells[cid]
        n_sam = sample_cells[cid]
        st, fam, rung, cond = cid.split("|")
        if n_sam == n_pop:
            certainty_cells.append(cid)
        elif n_sam == 1 and n_pop > 1:
            singleton_cells.append({"cell_id": cid, "N_c": n_pop, "n_c": n_sam})

        if st in ("H1_v4_accepted", "H2_v4_rejected_judge_clean"):
            h12_cells.append((cid, n_pop, n_sam, rows_by_cell[cid]))
        else:
            pair_tag = "AB" if cond in ("A", "B") else "CD"
            h3_groups_cells[(fam, rung, pair_tag)].append(cid)

    collapsed_h3_specs = []
    df_h12 = 0
    for cid, n_pop, n_sam, idxs in h12_cells:
        if n_pop > n_sam:
            if n_sam < 2:
                raise ValueError(f"Unexpected non-H3 singleton cell {cid} (N={n_pop}, n={n_sam})")
            df_h12 += n_sam - 1

    df_h3 = 0
    for (fam, rung, pair_tag), cids in sorted(h3_groups_cells.items()):
        n_pop_g = sum(pop_cells[c] for c in cids)
        n_sam_g = sum(sample_cells[c] for c in cids)
        if n_sam_g < 2 and n_pop_g > n_sam_g:
            raise ValueError(f"Collapsed H3 group {(fam, rung, pair_tag)} has n_g={n_sam_g} < 2")
        fpc_g = 1.0 - (n_sam_g / n_pop_g) if n_pop_g > 0 else 0.0
        if n_pop_g > n_sam_g and len(cids) >= 2:
            df_h3 += len(cids) - 1
        elif n_pop_g > n_sam_g and len(cids) == 1:
            df_h3 += n_sam_g - 1
        collapsed_h3_specs.append({
            "group_id": f"H3_v4_rejected_judge_flawed|{fam}|{rung}|{pair_tag}",
            "cells": cids,
            "L_g": len(cids),
            "N_g": n_pop_g,
            "n_g": n_sam_g,
            "fpc": round(fpc_g, 6),
        })

    design_df = df_h12 + df_h3

    def wolter_var_of_linearized(z: np.ndarray) -> float:
        var_terms: list[float] = []
        for _, n_pop, n_sam, idxs in h12_cells:
            if n_pop <= n_sam or n_sam <= 1:
                continue
            vals = [float(z[i]) for i in idxs]
            mean_c = math.fsum(vals) / n_sam
            s2_c = math.fsum((x - mean_c) ** 2 for x in vals) / (n_sam - 1.0)
            var_terms.append((n_pop * n_pop) * (1.0 - n_sam / n_pop) * (s2_c / n_sam))

        for spec in collapsed_h3_specs:
            n_pop_g = spec["N_g"]
            n_sam_g = spec["n_g"]
            if n_pop_g <= n_sam_g:
                continue
            cids = spec["cells"]
            l_g = len(cids)
            if l_g == 1:
                c0 = cids[0]
                idxs = rows_by_cell[c0]
                vals = [float(z[i]) for i in idxs]
                mean_c = math.fsum(vals) / n_sam_g
                s2 = math.fsum((x - mean_c) ** 2 for x in vals) / (n_sam_g - 1.0)
                var_terms.append((n_pop_g * n_pop_g) * (1.0 - n_sam_g / n_pop_g) * (s2 / n_sam_g))
            else:
                t_hats = []
                a_props = []
                for c in cids:
                    idxs = rows_by_cell[c]
                    w_c = pop_cells[c] / sample_cells[c]
                    t_hats.append(math.fsum(float(z[i]) for i in idxs) * w_c)
                    a_props.append(pop_cells[c] / n_pop_g)
                t_group = math.fsum(t_hats)
                fpc_g = 1.0 - (n_sam_g / n_pop_g)
                ss = math.fsum((th - ah * t_group) ** 2 for th, ah in zip(t_hats, a_props))
                var_terms.append(fpc_g * (l_g / (l_g - 1.0)) * ss)
        return max(0.0, math.fsum(var_terms))

    meta = {
        "method": "Wolter (2007, Ch. 2, Eq. 2.5.4) collapsed-strata Taylor-linearized ratio variance with FPC",
        "n_singleton_cells_n1_Ngt1": len(singleton_cells),
        "n_certainty_cells_n_eq_N": len(certainty_cells),
        "n_collapsed_h3_ab_cd_groups": len(collapsed_h3_specs),
        "min_collapsed_group_n_g": min(s["n_g"] for s in collapsed_h3_specs),
        "design_df": design_df,
        "singleton_cells": singleton_cells,
        "collapsed_groups_detail": collapsed_h3_specs,
    }
    return meta, wolter_var_of_linearized


def apply_serialized_threshold(score: float | None, contract: dict) -> bool:
    if score is None or (isinstance(score, float) and math.isnan(score)):
        return False
    tau = float(contract["tau"])
    direction = contract.get("score_direction", ">=")
    tie_rule = contract.get("tie_rule", "accept_on_tie")
    if direction == ">=":
        return float(score) >= tau if tie_rule == "accept_on_tie" else float(score) > tau
    raise ValueError(f"Unsupported score_direction: {direction}")


def select_calibration_thresholds(
    val_rows: list[dict],
    val_pop_strata: dict[str, int],
    val_sample_strata: dict[str, int],
    full_val_v4_frr_pct: float,
    gold_key: str = "factual_gold_valid",
) -> dict:
    w_st = {s: val_pop_strata[s] / val_sample_strata[s] for s in val_pop_strata}
    w_clean = math.fsum(w_st[r["stratum"]] for r in val_rows if r[gold_key])
    w_flawed = math.fsum(w_st[r["stratum"]] for r in val_rows if not r[gold_key])
    w_v4_fr = math.fsum(w_st[r["stratum"]] for r in val_rows if r[gold_key] and not r["v4"])
    target_val_ipw_frr = w_v4_fr / w_clean * 100.0

    u_clean = sum(1 for r in val_rows if r[gold_key])
    u_flawed = len(val_rows) - u_clean
    u_v4_fr = sum(1 for r in val_rows if r[gold_key] and not r["v4"])
    u_v4_fa = sum(1 for r in val_rows if (not r[gold_key]) and r["v4"])
    target_val_unw_frr = u_v4_fr / u_clean * 100.0

    grid = [float(f"{k / 1000.0:.3f}") for k in range(10, 991)]

    def eval_val_at(score_key: str, tau: float) -> dict:
        w_fr = math.fsum(w_st[r["stratum"]] for r in val_rows if r[gold_key] and r[score_key] < tau)
        w_fa = math.fsum(w_st[r["stratum"]] for r in val_rows if (not r[gold_key]) and r[score_key] >= tau)
        u_fr = sum(1 for r in val_rows if r[gold_key] and r[score_key] < tau)
        u_fa = sum(1 for r in val_rows if (not r[gold_key]) and r[score_key] >= tau)
        ipw_frr = w_fr / w_clean * 100.0
        ipw_far = w_fa / w_flawed * 100.0
        unw_frr = u_fr / u_clean * 100.0
        unw_far = u_fa / u_flawed * 100.0
        return {
            "ipw_far_pct": ipw_far,
            "ipw_frr_pct": ipw_frr,
            "ipw_youden_j": (1.0 - ipw_frr / 100.0) + (1.0 - ipw_far / 100.0) - 1.0,
            "unw_far_pct": unw_far,
            "unw_frr_pct": unw_frr,
            "unw_far_cp95_pct": clopper_pearson_ci95(u_fa, u_flawed),
            "unw_frr_cp95_pct": clopper_pearson_ci95(u_fr, u_clean),
            "unw_youden_j": (1.0 - unw_frr / 100.0) + (1.0 - unw_far / 100.0) - 1.0,
        }

    mc_evals = [(t, eval_val_at("mc_lin", t)) for t in grid]
    max_j = max(m["ipw_youden_j"] for _, m in mc_evals)
    best_j_plateau = [t for t, m in mc_evals if abs(m["ipw_youden_j"] - max_j) <= 1e-12]
    tau_mc_cal_j = best_j_plateau[len(best_j_plateau) // 2]

    min_mc_diff = min(abs(m["ipw_frr_pct"] - target_val_ipw_frr) for _, m in mc_evals)
    best_mc_match_plateau = [t for t, m in mc_evals if abs(abs(m["ipw_frr_pct"] - target_val_ipw_frr) - min_mc_diff) <= 1e-12]
    tau_mc_cal_match = best_mc_match_plateau[len(best_mc_match_plateau) // 2]

    lv_evals = [(t, eval_val_at("lv_score", t)) for t in grid]
    min_lv_diff = min(abs(m["ipw_frr_pct"] - target_val_ipw_frr) for _, m in lv_evals)
    best_lv_match_plateau = [t for t, m in lv_evals if abs(abs(m["ipw_frr_pct"] - target_val_ipw_frr) - min_lv_diff) <= 1e-12]
    tau_lv_cal_match = best_lv_match_plateau[len(best_lv_match_plateau) // 2]

    def mk_contract(score_field: str, tau_val: float, rule_name: str) -> dict:
        return {
            "rule_name": rule_name,
            "score_field": score_field,
            "tau": tau_val,
            "score_direction": ">=",
            "tie_rule": "accept_on_tie",
            "float_precision": "ieee754_float64",
            "unparsed_policy": "reject",
            "calibration_endpoint": "gold_passage_valid",
        }

    return {
        "calibration_split": "calibration_val",
        "calibration_endpoint": "gold_passage_valid",
        "calibration_sample_n": len(val_rows),
        "calibration_clean_n": u_clean,
        "calibration_flawed_n": u_flawed,
        "calibration_population_N": sum(val_pop_strata.values()),
        "calibration_population_strata": val_pop_strata,
        "calibration_sample_strata": val_sample_strata,
        "v4_calibration_reference": {
            "full_calibration_val_1152_judge_frr_pct": round(full_val_v4_frr_pct, 4),
            "val_sample_stratum_ipw_frr_pct": round(target_val_ipw_frr, 4),
            "val_sample_unweighted_frr_pct": round(target_val_unw_frr, 4),
            "val_sample_unweighted_frr_cp95_pct": clopper_pearson_ci95(u_v4_fr, u_clean),
            "val_sample_unweighted_far_cp95_pct": clopper_pearson_ci95(u_v4_fa, u_flawed),
        },
        "locked_thresholds": {
            "minicheck_cal_youden_j_tau": tau_mc_cal_j,
            "minicheck_cal_frr_match_tau": tau_mc_cal_match,
            "llm_verifier_cal_frr_match_tau": tau_lv_cal_match,
        },
        "locked_threshold_contracts": {
            "MiniCheck_DeBERTa_RawPipe_050": mk_contract("minicheck_raw_prob", 0.5, "fixed_literature_default"),
            "MiniCheck_DeBERTa_Linearized_050": mk_contract("minicheck_lin_prob", 0.5, "fixed_literature_default"),
            "MiniCheck_DeBERTa_Linearized_CalJ": mk_contract("minicheck_lin_prob", tau_mc_cal_j, "calibration_same_endpoint_youden_j"),
            "MiniCheck_DeBERTa_Linearized_CalMatch": mk_contract("minicheck_lin_prob", tau_mc_cal_match, "calibration_same_endpoint_frr_locked"),
            "ZeroShot_CrossFamily_LLM_Verifier_CalMatch": mk_contract("llm_verifier_score", tau_lv_cal_match, "calibration_same_endpoint_frr_locked"),
        },
        "calibration_metrics_at_locked_tau": {
            "minicheck_cal_youden_j": eval_val_at("mc_lin", tau_mc_cal_j),
            "minicheck_cal_frr_match": eval_val_at("mc_lin", tau_mc_cal_match),
            "llm_verifier_cal_frr_match": eval_val_at("lv_score", tau_lv_cal_match),
        },
    }


def recompute_306_gold_and_ht(out_json: Path) -> dict:
    GOLD_V5_DIR.mkdir(parents=True, exist_ok=True)
    aud_a_all = json.loads((GOLD_V5_DIR / "raw_pass_a_nonself_1046.json").read_text(encoding="utf-8"))
    aud_b_all = json.loads((GOLD_V5_DIR / "raw_pass_b_nonself_1046.json").read_text(encoding="utf-8"))
    resolved_all = json.loads((GOLD_V5_DIR / "all_1046_resolved_gold_v5.json").read_text(encoding="utf-8"))
    ids_55_ref = set(json.loads((EVIDENCE / "auditor_a_55_qwen_l3_supp.json").read_text(encoding="utf-8")).keys())

    cloned_check = sum(
        1 for k in ids_55_ref if aud_a_all[k]["reason"].strip() == aud_b_all[k]["reason"].strip()
    )
    if cloned_check != 0:
        raise RuntimeError(f"Cloned reason strings detected in s1_qwen55: {cloned_check}")

    cases_raw = json.loads((EVIDENCE / "cases_v2.json").read_text(encoding="utf-8"))["cases"]
    cases = {c["group"]: c for c in cases_raw if c["split_role"] == "sealed_heldout"}
    val_cases = {c["group"]: c for c in cases_raw if c["split_role"] == "calibration_val"}
    fit = json.loads((EVIDENCE / "verifier_fit_v2.json").read_text(encoding="utf-8"))

    mc_val = {r["id"]: r for r in json.loads((EVIDENCE / "minicheck_val120_linearized.json").read_text(encoding="utf-8"))}
    mc_lin_306 = {r["id"]: r for r in json.loads((EVIDENCE / "minicheck_held240_linearized.json").read_text(encoding="utf-8"))}
    mc_raw_306 = {r["id"]: r for r in json.loads((EVIDENCE / "minicheck_held240_rawpipe.json").read_text(encoding="utf-8"))}
    mc_supp_55 = json.loads((EVIDENCE / "minicheck_qwen55_supp.json").read_text(encoding="utf-8"))
    mc_lin = {**mc_lin_306, **{r["id"]: r for r in mc_supp_55["linearized"]}}
    mc_raw = {**mc_raw_306, **{r["id"]: r for r in mc_supp_55["rawpipe"]}}

    llm_cache_306 = json.loads((EVIDENCE / "audit240_multi_family_cache.json").read_text(encoding="utf-8"))
    llm_supp = json.loads((EVIDENCE / "llm_verifier_val_and_qwen55_supp.json").read_text(encoding="utf-8"))
    llm_cache = {**llm_cache_306, **llm_supp["qwen55_multi_family_cache"]}
    val_llm_ver = llm_supp["val120_llm_verifier"]

    prior_80_ids = {
        r["blind_id"]
        for r in csv.DictReader((EVIDENCE / "sealed_heldout-v4-incremental-80-audit.csv").open(encoding="utf-8"))
    }

    sc_val = EVIDENCE / "scoring_v2/calibration_val"
    pkt_val = {r["id"]: r["prose"] for r in json.loads((sc_val / "blind-packet.json").read_text(encoding="utf-8"))}
    prose_val = {r["id"]: r for r in json.loads((sc_val / "prose-labels.json").read_text(encoding="utf-8"))["rows"]}
    unb_val = {r["id"]: r for r in json.loads((sc_val / "id-labels.json").read_text(encoding="utf-8"))["rows"]}
    val_v5_path = GOLD_V5_DIR / "val120_133_reconciled_gold_v5.json"
    if val_v5_path.is_file():
        val_fp_gold = json.loads(val_v5_path.read_text(encoding="utf-8"))["rows_by_id"]
    else:
        val_fp_gold = json.loads((EVIDENCE / "val120_full_passage_gold.json").read_text(encoding="utf-8"))

    val_pop_strata = {"H1_v4_accepted": 0, "H2_v4_rejected_judge_clean": 0, "H3_v4_rejected_judge_flawed": 0}
    val_sample_strata = {"H1_v4_accepted": 0, "H2_v4_rejected_judge_clean": 0, "H3_v4_rejected_judge_flawed": 0}
    val_full_clean = 0
    val_full_v4_fr = 0
    val_rows = []
    for vid, ent in sorted(unb_val.items()):
        c = val_cases[ent["group"]]
        shown = verifier_v2.shown_rows_for_entry(c, ent)
        t_scope = verifier_v2.make_target_scope(c)
        v_dec, _ = verifier_v2.arena_passage_decisions(pkt_val[vid], c["targets"], shown, t_scope, fit)
        v4_ok = bool(v_dec["V4_full_scope_passage_gate"])
        j_lbls = prose_val[vid]["cross_family_judge"]["labels"]
        j_clean = all(j_lbls.get(t["method"]) == "correct" for t in c["targets"])
        st = classify_stratum(v4_ok, j_clean)
        val_pop_strata[st] += 1
        if j_clean:
            val_full_clean += 1
            if not v4_ok:
                val_full_v4_fr += 1
        if vid in mc_val:
            val_sample_strata[st] += 1
            lv_rec = val_llm_ver[vid]
            lv_parsed = parse_annotator_json_fixed(lv_rec["raw_response"]) if "raw_response" in lv_rec else lv_rec["parsed"]
            val_rows.append({
                "id": vid,
                "stratum": st,
                "j_clean": j_clean,
                "factual_gold_valid": bool(val_fp_gold[vid]["factual_passage_valid"]),
                "strict_gold_valid": bool(val_fp_gold[vid]["strict_passage_valid"]),
                "v4": v4_ok,
                "mc_lin": float(mc_val[vid]["min_sentence_support_prob"]),
                "lv_score": float(lv_parsed["support_score"]),
                "lv_accept": bool(lv_parsed["overall_passage_valid"]),
            })

    full_val_v4_frr_pct = val_full_v4_fr / val_full_clean * 100.0
    cal_info = select_calibration_thresholds(val_rows, val_pop_strata, val_sample_strata, full_val_v4_frr_pct, gold_key="factual_gold_valid")
    cal_info["legacy_target_judge_calibration"] = select_calibration_thresholds(val_rows, val_pop_strata, val_sample_strata, full_val_v4_frr_pct, gold_key="j_clean")
    tau_mc_cal_j = cal_info["locked_thresholds"]["minicheck_cal_youden_j_tau"]
    tau_mc_cal_match = cal_info["locked_thresholds"]["minicheck_cal_frr_match_tau"]
    tau_lv_cal_match = cal_info["locked_thresholds"]["llm_verifier_cal_frr_match_tau"]

    sc_held = EVIDENCE / "scoring_v2/sealed_heldout"
    pkt_held = {r["id"]: r["prose"] for r in json.loads((sc_held / "blind-packet.json").read_text(encoding="utf-8"))}
    unb_held = {r["id"]: r for r in json.loads((sc_held / "id-labels.json").read_text(encoding="utf-8"))["rows"]}
    prose_held = {r["id"]: r for r in json.loads((sc_held / "prose-labels.json").read_text(encoding="utf-8"))["rows"]}

    h_counts = {"H1_v4_accepted": 0, "H2_v4_rejected_judge_clean": 0, "H3_v4_rejected_judge_flawed": 0}
    stratum_by_id: dict[str, str] = {}
    cell_by_id: dict[str, str] = {}
    pop_cells: Counter[str] = Counter()

    for bid, entry in sorted(unb_held.items()):
        c = cases[entry["group"]]
        shown = verifier_v2.shown_rows_for_entry(c, entry)
        t_scope = verifier_v2.make_target_scope(c)
        v_dec, _ = verifier_v2.arena_passage_decisions(pkt_held[bid], c["targets"], shown, t_scope, fit)
        j_lbls = prose_held[bid]["cross_family_judge"]["labels"]
        j_clean = all(j_lbls.get(t["method"]) == "correct" for t in c["targets"])
        st = classify_stratum(bool(v_dec["V4_full_scope_passage_gate"]), j_clean)
        cid = make_cell_id(st, entry["model_family"], entry["rung"], entry["condition"])
        h_counts[st] += 1
        stratum_by_id[bid] = st
        cell_by_id[bid] = cid
        pop_cells[cid] += 1

    ids_306 = set(mc_lin_306.keys())
    ids_55 = set(ids_55_ref)
    ids_361 = ids_306 | ids_55
    assert len(ids_306) == 306 and len(ids_55) == 55 and len(ids_361) == 361

    sample_cells_306: Counter[str] = Counter(cell_by_id[bid] for bid in ids_306)
    sample_cells_361: Counter[str] = Counter(cell_by_id[bid] for bid in ids_361)
    assert all(sample_cells_361[cid] >= 1 for cid in pop_cells)

    sampled_by_st_306 = Counter(stratum_by_id[bid] for bid in ids_306)
    sampled_by_st_361 = Counter(stratum_by_id[bid] for bid in ids_361)
    legacy_coarse_weights_306 = {st: h_counts[st] / sampled_by_st_306[st] for st in h_counts}

    ordered_361_ids = sorted(ids_361, key=lambda i: (STRATUM_ORDER[stratum_by_id[i]], i))

    rows_361: list[dict] = []
    rows_306_legacy_csv: list[dict] = []
    disagreement_ledger_43: list[dict] = []
    qwen55_disagreement_ledger: list[dict] = []

    for bid in ordered_361_ids:
        entry = unb_held[bid]
        c = cases[entry["group"]]
        shown = verifier_v2.shown_rows_for_entry(c, entry)
        t_scope = verifier_v2.make_target_scope(c)
        prose = pkt_held[bid]
        st = stratum_by_id[bid]
        cid = cell_by_id[bid]
        n_pop_c = pop_cells[cid]
        n_sam_c = sample_cells_361[cid]
        exact_cell_w = n_pop_c / n_sam_c

        pa = aud_a_all[bid]
        pb = aud_b_all[bid]
        res_g = resolved_all[bid]
        g_scope = bool(res_g["gold_scope_ok"])
        g_qual = bool(res_g["gold_qual_ok"])
        g_extra = bool(res_g["gold_extra_ok"])
        g_strict_only = bool(res_g["gold_strict_target_only_ok"])
        g_factual = bool(res_g["gold_passage_valid"])
        g_strict = bool(res_g["gold_strict_passage_valid"])
        adj_src = str(res_g["adjudication_source"])
        adj_note = str(res_g["adjudication_note"])

        is_dis = (
            bool(pa["factual_passage_valid"]) != bool(pb["factual_passage_valid"])
            or bool(pa["strict_passage_valid"]) != bool(pb["strict_passage_valid"])
            or adj_src != "unanimous_nonself_dual_llm_consensus"
        )
        if is_dis:
            ledger_rec = {
                "blind_id": bid,
                "stratum": st,
                "cell_ipw_weight": round(exact_cell_w, 4),
                "pass_a_family": pa["auditor_model_family"],
                "pass_b_family": pb["auditor_model_family"],
                "pass_a_factual": bool(pa["factual_passage_valid"]),
                "pass_b_factual": bool(pb["factual_passage_valid"]),
                "adjudicated_factual": g_factual,
                "adjudicated_strict": g_strict,
                "adjudication_source": adj_src,
                "pass_a_reason": pa["reason"],
                "pass_b_reason": pb["reason"],
                "adjudication_note": adj_note,
            }
            if bid in ids_55:
                qwen55_disagreement_ledger.append(ledger_rec)
            else:
                disagreement_ledger_43.append(ledger_rec)
        g_strict = bool(g_factual and g_strict_only)

        ja_f, jb_f, lv_f = ROTATION[entry["model_family"]]
        ja_rec = llm_cache[f"{bid}::ann_a::{ja_f}"]
        jb_rec = llm_cache[f"{bid}::ann_b::{jb_f}"]
        lv_rec = llm_cache[f"{bid}::llm_ver::{lv_f}"]
        ja_p = parse_annotator_json_fixed(ja_rec["raw_response"]) if "raw_response" in ja_rec else ja_rec["parsed"]
        jb_p = parse_annotator_json_fixed(jb_rec["raw_response"]) if "raw_response" in jb_rec else jb_rec["parsed"]
        lv_p = parse_annotator_json_fixed(lv_rec["raw_response"]) if "raw_response" in lv_rec else lv_rec["parsed"]

        v_dec, _ = verifier_v2.arena_passage_decisions(prose, c["targets"], shown, t_scope, fit)
        shown_nums = {row["score"] for row in shown}
        prose_nums = [m.group(0) for m in re.finditer(r"(?<![\w.])\d+\.\d+(?!\s*%)", prose)]
        v0_tok = bool(prose_nums) and all(n in shown_nums for n in prose_nums)
        v4_arth = study1_sensitivity_v4.check_v4_arth_passage(prose, c["targets"], shown, t_scope, strict_target_only=False)
        v4_strict = study1_sensitivity_v4.check_v4_arth_passage(prose, c["targets"], shown, t_scope, strict_target_only=True)

        base_fields = {
            "blind_id": bid,
            "stratum": st,
            "group": entry["group"],
            "dataset": c["dataset"],
            "rung": entry["rung"],
            "condition": entry["condition"],
            "editor_family": entry["model_family"],
            "auditor_a_factual_valid": bool(pa["factual_passage_valid"]),
            "auditor_b_factual_valid": bool(pb["factual_passage_valid"]),
            "auditor_a_strict_valid": bool(pa["strict_passage_valid"]),
            "auditor_b_strict_valid": bool(pb["strict_passage_valid"]),
            "gold_scope_ok": g_scope,
            "gold_qual_ok": g_qual,
            "gold_extra_ok": g_extra,
            "gold_strict_target_only_ok": g_strict_only,
            "gold_passage_valid": g_factual,
            "gold_strict_passage_valid": g_strict,
            "adjudication_source": adj_src,
            "adjudication_note": adj_note,
            "llm_judge_a_family": ja_f,
            "llm_judge_b_family": jb_f,
            "llm_verifier_family": lv_f,
            "llm_judge_a_valid": bool(ja_p["overall_passage_valid"]),
            "llm_judge_b_valid": bool(jb_p["overall_passage_valid"]),
            "V0_token_set_membership": v0_tok,
            "V1_scoped_numeric": bool(v_dec["V1_numeric"]),
            "V2_fields_only": bool(v_dec["V2_fields_only"]),
            "V3_panel_anchor": bool(v_dec["V3_panel_anchor_only"]),
            "V4_full_scope_gate": bool(v_dec["V4_full_scope_passage_gate"]),
            "V4_arth_gate": bool(v4_arth),
            "V4_strict_gate": bool(v4_strict),
            "minicheck_lin_prob": float(mc_lin[bid]["min_sentence_support_prob"]),
            "minicheck_raw_prob": float(mc_raw[bid]["min_sentence_support_prob"]),
            "llm_verifier_accept": bool(lv_p["overall_passage_valid"]),
            "llm_verifier_score": float(lv_p["support_score"]),
            "blinded_prose": prose,
        }

        row_361 = {
            "blind_id": bid,
            "stratum": st,
            "cell_id": cid,
            "cell_N": n_pop_c,
            "cell_n": n_sam_c,
            "cell_ipw_weight": exact_cell_w,
            "audit_wave": "qwen_l3_supp_55" if bid in ids_55 else "original_306",
            "prior_dev_80_overlap": bid in prior_80_ids,
            **{k: v for k, v in base_fields.items() if k not in ("blind_id", "stratum")},
        }
        rows_361.append(row_361)

        if bid in ids_306:
            rows_306_legacy_csv.append({
                "blind_id": bid,
                "stratum": st,
                "ht_weight": round(n_pop_c / sample_cells_306[cid], 6),
                **{k: v for k, v in base_fields.items() if k not in ("blind_id", "stratum")},
            })

    assert abs(math.fsum(r["cell_ipw_weight"] for r in rows_361) - 1728.0) <= 1e-9

    csv_361 = EVIDENCE / "sealed_heldout-361-complete-frame-audit.csv"
    csv_361_rows = [{**r, "cell_ipw_weight": round(r["cell_ipw_weight"], 8)} for r in rows_361]
    with csv_361.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_361_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_361_rows)

    csv_240 = EVIDENCE / "sealed_heldout-240-full-passage-audit.csv"
    with csv_240.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_306_legacy_csv[0].keys()))
        w.writeheader()
        w.writerows(rows_306_legacy_csv)

    def build_iaa_block(subset_rows: list[dict]) -> dict:
        ov_k, ov_ag = kap_pair(
            [int(r["auditor_a_factual_valid"]) for r in subset_rows],
            [int(r["auditor_b_factual_valid"]) for r in subset_rows],
        )
        st_k, st_ag = kap_pair(
            [int(r["auditor_a_strict_valid"]) for r in subset_rows],
            [int(r["auditor_b_strict_valid"]) for r in subset_rows],
        )
        llm_k, llm_ag = kap_pair(
            [int(r["llm_judge_a_valid"]) for r in subset_rows],
            [int(r["llm_judge_b_valid"]) for r in subset_rows],
        )
        sc_k, sc_ag = kap_pair(
            [int(aud_a_all[r["blind_id"]]["target_scope_and_scores_ok"]) for r in subset_rows],
            [int(aud_b_all[r["blind_id"]]["target_scope_and_scores_ok"]) for r in subset_rows],
        )
        qu_k, qu_ag = kap_pair(
            [int(aud_a_all[r["blind_id"]]["qualitative_direction_ok"]) for r in subset_rows],
            [int(aud_b_all[r["blind_id"]]["qualitative_direction_ok"]) for r in subset_rows],
        )
        ex_k, ex_ag = kap_pair(
            [int(aud_a_all[r["blind_id"]]["factual_extra_numbers_ok"]) for r in subset_rows],
            [int(aud_b_all[r["blind_id"]]["factual_extra_numbers_ok"]) for r in subset_rows],
        )
        so_k, _ = kap_pair(
            [int(aud_a_all[r["blind_id"]]["strict_target_only_scope_ok"]) for r in subset_rows],
            [int(aud_b_all[r["blind_id"]]["strict_target_only_scope_ok"]) for r in subset_rows],
        )
        return {
            "n_passages": len(subset_rows),
            "scope_and_scores_kappa": sc_k,
            "scope_and_scores_raw_agree_pct": sc_ag,
            "qualitative_direction_kappa": qu_k,
            "qualitative_direction_raw_agree_pct": qu_ag,
            "derived_extra_numbers_kappa": ex_k,
            "derived_extra_numbers_raw_agree_pct": ex_ag,
            "strict_target_only_scope_kappa": so_k,
            "overall_passage_kappa": ov_k,
            "overall_passage_raw_agree_pct": ov_ag,
            "strict_passage_kappa": st_k,
            "strict_passage_raw_agree_pct": st_ag,
            "zeroshot_llm_boolean_judge_kappa": llm_k,
            "zeroshot_llm_boolean_judge_raw_agree_pct": llm_ag,
        }

    rows_306_sub = [r for r in rows_361 if r["audit_wave"] == "original_306"]
    rows_55_sub = [r for r in rows_361 if r["audit_wave"] == "qwen_l3_supp_55"]
    rows_80_dev = [r for r in rows_361 if r["prior_dev_80_overlap"]]
    rows_226_unseen = [r for r in rows_306_sub if not r["prior_dev_80_overlap"]]
    rows_281_unseen = [r for r in rows_361 if not r["prior_dev_80_overlap"]]
    assert len(rows_80_dev) == 80 and len(rows_226_unseen) == 226 and len(rows_281_unseen) == 281

    iaa_361 = build_iaa_block(rows_361)
    iaa_281_unseen = build_iaa_block(rows_281_unseen)
    iaa_306 = build_iaa_block(rows_306_sub)
    iaa_55 = build_iaa_block(rows_55_sub)

    wolter_meta, wolter_var_fn = build_wolter_variance_structure(rows_361, dict(pop_cells), dict(sample_cells_361))
    design_df = wolter_meta["design_df"]
    t_crit = float(stats.t.ppf(0.975, df=design_df))
    z_crit = 1.959963984540054

    blocks_sorted = sorted({r["group"] for r in rows_361})
    assert len(blocks_sorted) == 36
    block_idx_map = {g: i for i, g in enumerate(blocks_sorted)}
    rng = np.random.default_rng(BOOT_SEED)
    boot_picks = rng.integers(0, len(blocks_sorted), size=(BOOT_RESAMPLES, len(blocks_sorted)))
    boot_mult = np.zeros((BOOT_RESAMPLES, len(blocks_sorted)), dtype=np.float64)
    for b_col in range(len(blocks_sorted)):
        np.add.at(boot_mult, (np.arange(BOOT_RESAMPLES), boot_picks[:, b_col]), 1.0)

    row_blocks = np.array([block_idx_map[r["group"]] for r in rows_361], dtype=np.int64)

    h2_unseen_weight = h_counts["H2_v4_rejected_judge_clean"] / 66.0
    unseen_281_weights = [
        (h2_unseen_weight if r["stratum"] == "H2_v4_rejected_judge_clean" else r["cell_ipw_weight"])
        for r in rows_281_unseen
    ]
    unseen_1648_weights = [
        (1.0 if r["stratum"] == "H2_v4_rejected_judge_clean" else r["cell_ipw_weight"])
        for r in rows_281_unseen
    ]
    assert abs(math.fsum(unseen_281_weights) - 1728.0) <= 1e-9
    assert abs(math.fsum(unseen_1648_weights) - 1648.0) <= 1e-9
    row_blocks_281 = np.array([block_idx_map[r["group"]] for r in rows_281_unseen], dtype=np.int64)

    sam_281_fine = Counter(r["cell_id"] for r in rows_281_unseen)
    uncovered_281_fine_N = sum(pop_cells[c] for c in pop_cells if sam_281_fine[c] == 0)
    assert uncovered_281_fine_N == 28

    def eval_unseen_281_primary(accept_fn, gold_key: str = "gold_passage_valid") -> dict:
        acc_list = [bool(accept_fn(r)) for r in rows_281_unseen]
        gold_list = [bool(r[gold_key]) for r in rows_281_unseen]

        w_clean = math.fsum(w for w, g in zip(unseen_281_weights, gold_list) if g)
        w_flawed = math.fsum(w for w, g in zip(unseen_281_weights, gold_list) if not g)
        w_fa = math.fsum(w for w, g, a in zip(unseen_281_weights, gold_list, acc_list) if (not g) and a)
        w_fr = math.fsum(w for w, g, a in zip(unseen_281_weights, gold_list, acc_list) if g and (not a))
        w_acc = math.fsum(w for w, a in zip(unseen_281_weights, acc_list) if a)

        far_pct = (w_fa / w_flawed * 100.0) if w_flawed > 0 else 0.0
        frr_pct = (w_fr / w_clean * 100.0) if w_clean > 0 else 0.0

        b_flaw = np.array(
            [math.fsum(w for idx, (w, g) in enumerate(zip(unseen_281_weights, gold_list)) if row_blocks_281[idx] == b and not g) for b in range(36)],
            dtype=np.float64,
        )
        b_clean = np.array(
            [math.fsum(w for idx, (w, g) in enumerate(zip(unseen_281_weights, gold_list)) if row_blocks_281[idx] == b and g) for b in range(36)],
            dtype=np.float64,
        )
        b_fa = np.array(
            [math.fsum(w for idx, (w, g, a) in enumerate(zip(unseen_281_weights, gold_list, acc_list)) if row_blocks_281[idx] == b and (not g) and a) for b in range(36)],
            dtype=np.float64,
        )
        b_fr = np.array(
            [math.fsum(w for idx, (w, g, a) in enumerate(zip(unseen_281_weights, gold_list, acc_list)) if row_blocks_281[idx] == b and g and (not a)) for b in range(36)],
            dtype=np.float64,
        )
        boot_far = (boot_mult @ b_fa) / (boot_mult @ b_flaw) * 100.0
        boot_frr = (boot_mult @ b_fr) / (boot_mult @ b_clean) * 100.0
        se_far = float(np.std(boot_far, ddof=1))
        se_frr = float(np.std(boot_frr, ddof=1))

        cov_fine_w = [pop_cells[r["cell_id"]] / sam_281_fine[r["cell_id"]] for r in rows_281_unseen]
        cf_clean = math.fsum(w for w, g in zip(cov_fine_w, gold_list) if g)
        cf_flaw = math.fsum(w for w, g in zip(cov_fine_w, gold_list) if not g)
        cf_fa = math.fsum(w for w, g, a in zip(cov_fine_w, gold_list, acc_list) if (not g) and a)
        cf_fr = math.fsum(w for w, g, a in zip(cov_fine_w, gold_list, acc_list) if g and (not a))

        far_lo = cf_fa / (cf_flaw + uncovered_281_fine_N) * 100.0
        far_hi = (cf_fa + uncovered_281_fine_N) / (cf_flaw + uncovered_281_fine_N) * 100.0
        frr_lo = cf_fr / (cf_clean + uncovered_281_fine_N) * 100.0
        frr_hi = (cf_fr + uncovered_281_fine_N) / (cf_clean + uncovered_281_fine_N) * 100.0

        u281 = unweighted_eval(rows_281_unseen, accept_fn, gold_key)
        flaw_ws = [w for w, g in zip(unseen_281_weights, gold_list) if not g]
        clean_ws = [w for w, g in zip(unseen_281_weights, gold_list) if g]

        c_1648 = math.fsum(w for w, g in zip(unseen_1648_weights, gold_list) if g)
        f_1648 = math.fsum(w for w, g in zip(unseen_1648_weights, gold_list) if not g)
        fa_1648 = math.fsum(w for w, g, a in zip(unseen_1648_weights, gold_list, acc_list) if (not g) and a)
        fr_1648 = math.fsum(w for w, g, a in zip(unseen_1648_weights, gold_list, acc_list) if g and (not a))
        far_1648 = (fa_1648 / f_1648 * 100.0) if f_1648 > 0 else 0.0
        frr_1648 = (fr_1648 / c_1648 * 100.0) if c_1648 > 0 else 0.0

        b_flaw_1648 = np.array(
            [math.fsum(w for idx, (w, g) in enumerate(zip(unseen_1648_weights, gold_list)) if row_blocks_281[idx] == b and not g) for b in range(36)],
            dtype=np.float64,
        )
        b_clean_1648 = np.array(
            [math.fsum(w for idx, (w, g) in enumerate(zip(unseen_1648_weights, gold_list)) if row_blocks_281[idx] == b and g) for b in range(36)],
            dtype=np.float64,
        )
        b_fa_1648 = np.array(
            [math.fsum(w for idx, (w, g, a) in enumerate(zip(unseen_1648_weights, gold_list, acc_list)) if row_blocks_281[idx] == b and (not g) and a) for b in range(36)],
            dtype=np.float64,
        )
        b_fr_1648 = np.array(
            [math.fsum(w for idx, (w, g, a) in enumerate(zip(unseen_1648_weights, gold_list, acc_list)) if row_blocks_281[idx] == b and g and (not a)) for b in range(36)],
            dtype=np.float64,
        )
        boot_far_1648 = (boot_mult @ b_fa_1648) / (boot_mult @ b_flaw_1648) * 100.0
        boot_frr_1648 = (boot_mult @ b_fr_1648) / (boot_mult @ b_clean_1648) * 100.0
        se_far_1648 = float(np.std(boot_far_1648, ddof=1))
        se_frr_1648 = float(np.std(boot_frr_1648, ddof=1))

        acc_80 = sum(1 for r in rows_80_dev if bool(accept_fn(r)))
        rej_80 = len(rows_80_dev) - acc_80
        m80_far_lo = fa_1648 / (f_1648 + rej_80) * 100.0
        m80_far_hi = (fa_1648 + acc_80) / (f_1648 + acc_80) * 100.0
        m80_frr_lo = fr_1648 / (c_1648 + acc_80) * 100.0
        m80_frr_hi = (fr_1648 + rej_80) / (c_1648 + rej_80) * 100.0

        flaw_ws_1648 = [w for w, g in zip(unseen_1648_weights, gold_list) if not g]
        clean_ws_1648 = [w for w, g in zip(unseen_1648_weights, gold_list) if g]

        return {
            "n_unseen": len(rows_281_unseen),
            "unseen_1648_clean_N": round(c_1648, 1),
            "unseen_1648_flawed_N": round(f_1648, 1),
            "unseen_1648_far_pct": round(far_1648, 2),
            "unseen_1648_frr_pct": round(frr_1648, 2),
            "unseen_1648_far_se_pct": round(se_far_1648, 2),
            "unseen_1648_frr_se_pct": round(se_frr_1648, 2),
            "unseen_1648_far_ci95_pct": [round(float(np.percentile(boot_far_1648, 2.5)), 2), round(float(np.percentile(boot_far_1648, 97.5)), 2)],
            "unseen_1648_frr_ci95_pct": [round(float(np.percentile(boot_frr_1648, 2.5)), 2), round(float(np.percentile(boot_frr_1648, 97.5)), 2)],
            "unseen_1648_kish_ess_far": kish_ess(flaw_ws_1648),
            "unseen_1648_kish_ess_frr": kish_ess(clean_ws_1648),
            "quarantined_80_accepted_A": acc_80,
            "quarantined_80_rejected_R": rej_80,
            "manski_80_quarantined_bounds_far_pct": [round(m80_far_lo, 2), round(m80_far_hi, 2)],
            "manski_80_quarantined_bounds_frr_pct": [round(m80_frr_lo, 2), round(m80_frr_hi, 2)],
            "manski_80_imbens_manski_ci95_far_pct": imbens_manski_ci95(m80_far_lo, m80_far_hi, se_far_1648, se_far_1648),
            "manski_80_imbens_manski_ci95_frr_pct": imbens_manski_ci95(m80_frr_lo, m80_frr_hi, se_frr_1648, se_frr_1648),
            "post_strat_clean_N": round(w_clean, 1),
            "post_strat_flawed_N": round(w_flawed, 1),
            "post_strat_far_pct": round(far_pct, 2),
            "post_strat_frr_pct": round(frr_pct, 2),
            "post_strat_far_exact_pct": far_pct,
            "post_strat_frr_exact_pct": frr_pct,
            "post_strat_review_workload_pct": round((1728.0 - w_acc) / 1728.0 * 100.0, 2),
            "block36_boot_far_se_pct": round(se_far, 2),
            "block36_boot_far_ci95_pct": [round(float(np.percentile(boot_far, 2.5)), 2), round(float(np.percentile(boot_far, 97.5)), 2)],
            "block36_boot_frr_se_pct": round(se_frr, 2),
            "block36_boot_frr_ci95_pct": [round(float(np.percentile(boot_frr, 2.5)), 2), round(float(np.percentile(boot_frr, 97.5)), 2)],
            "kish_ess_far": kish_ess(flaw_ws),
            "kish_ess_frr": kish_ess(clean_ws),
            "plugin_28_fine_h2_bounds_far_pct": [round(far_lo, 2), round(far_hi, 2)],
            "plugin_28_fine_h2_bounds_frr_pct": [round(frr_lo, 2), round(frr_hi, 2)],
            "imbens_manski_ci95_far_pct": imbens_manski_ci95(far_lo, far_hi, se_far, se_far),
            "imbens_manski_ci95_frr_pct": imbens_manski_ci95(frr_lo, frr_hi, se_frr, se_frr),
            "unweighted": u281,
        }

    def eval_complete_frame_361(accept_fn, gold_key: str = "gold_passage_valid") -> tuple[dict, dict]:
        acc_list = [bool(accept_fn(r)) for r in rows_361]
        gold_list = [bool(r[gold_key]) for r in rows_361]
        acc_arr = np.array([1.0 if a else 0.0 for a in acc_list], dtype=np.float64)
        gold_arr = np.array([1.0 if g else 0.0 for g in gold_list], dtype=np.float64)
        flaw_arr = 1.0 - gold_arr
        fa_ind = flaw_arr * acc_arr
        fr_ind = gold_arr * (1.0 - acc_arr)

        w_clean = math.fsum(r["cell_ipw_weight"] for r, g in zip(rows_361, gold_list) if g)
        w_flawed = math.fsum(r["cell_ipw_weight"] for r, g in zip(rows_361, gold_list) if not g)
        w_tot = w_clean + w_flawed
        w_fa = math.fsum(r["cell_ipw_weight"] for r, g, a in zip(rows_361, gold_list, acc_list) if (not g) and a)
        w_fr = math.fsum(r["cell_ipw_weight"] for r, g, a in zip(rows_361, gold_list, acc_list) if g and (not a))
        w_acc = math.fsum(r["cell_ipw_weight"] for r, a in zip(rows_361, acc_list) if a)

        far_ratio = w_fa / w_flawed if w_flawed > 0 else 0.0
        frr_ratio = w_fr / w_clean if w_clean > 0 else 0.0

        z_far = (fa_ind - far_ratio * flaw_arr) / w_flawed
        z_frr = (fr_ind - frr_ratio * gold_arr) / w_clean

        se_far_pp = math.sqrt(wolter_var_fn(z_far)) * 100.0
        se_frr_pp = math.sqrt(wolter_var_fn(z_frr)) * 100.0

        b_flaw = np.array(
            [math.fsum(r["cell_ipw_weight"] for idx, (r, g) in enumerate(zip(rows_361, gold_list)) if row_blocks[idx] == b and not g) for b in range(36)],
            dtype=np.float64,
        )
        b_clean = np.array(
            [math.fsum(r["cell_ipw_weight"] for idx, (r, g) in enumerate(zip(rows_361, gold_list)) if row_blocks[idx] == b and g) for b in range(36)],
            dtype=np.float64,
        )
        b_fa = np.array(
            [math.fsum(r["cell_ipw_weight"] for idx, (r, g, a) in enumerate(zip(rows_361, gold_list, acc_list)) if row_blocks[idx] == b and (not g) and a) for b in range(36)],
            dtype=np.float64,
        )
        b_fr = np.array(
            [math.fsum(r["cell_ipw_weight"] for idx, (r, g, a) in enumerate(zip(rows_361, gold_list, acc_list)) if row_blocks[idx] == b and g and (not a)) for b in range(36)],
            dtype=np.float64,
        )

        boot_far_pct = (boot_mult @ b_fa) / (boot_mult @ b_flaw) * 100.0
        boot_frr_pct = (boot_mult @ b_fr) / (boot_mult @ b_clean) * 100.0

        u361 = unweighted_eval(rows_361, accept_fn, gold_key)
        u306 = unweighted_eval(rows_306_sub, accept_fn, gold_key)
        u281 = unweighted_eval(rows_281_unseen, accept_fn, gold_key)
        u80 = unweighted_eval(rows_80_dev, accept_fn, gold_key)

        far_pct = far_ratio * 100.0
        frr_pct = frr_ratio * 100.0
        flaw_ws_361 = [r["cell_ipw_weight"] for r, g in zip(rows_361, gold_list) if not g]
        clean_ws_361 = [r["cell_ipw_weight"] for r, g in zip(rows_361, gold_list) if g]

        summary = {
            "ht_estimated_clean_N": round(w_clean, 1),
            "ht_estimated_flawed_N": round(w_flawed, 1),
            "ht_far_pct": round(far_pct, 2),
            "ht_frr_pct": round(frr_pct, 2),
            "ht_far_exact_pct": far_pct,
            "ht_frr_exact_pct": frr_pct,
            "ht_review_workload_pct": round((w_tot - w_acc) / w_tot * 100.0, 2),
            "kish_ess_far": kish_ess(flaw_ws_361),
            "kish_ess_frr": kish_ess(clean_ws_361),
            "max_flawed_ipw_weight": round(max(flaw_ws_361), 2) if flaw_ws_361 else 0.0,
            "wolter_far_se_pct": round(se_far_pp, 2),
            "wolter_far_ci95_pct": [round(max(0.0, far_pct - t_crit * se_far_pp), 2), round(min(100.0, far_pct + t_crit * se_far_pp), 2)],
            "wolter_far_norm_ci95_pct": [round(max(0.0, far_pct - z_crit * se_far_pp), 2), round(min(100.0, far_pct + z_crit * se_far_pp), 2)],
            "wolter_frr_se_pct": round(se_frr_pp, 2),
            "wolter_frr_ci95_pct": [round(max(0.0, frr_pct - t_crit * se_frr_pp), 2), round(min(100.0, frr_pct + t_crit * se_frr_pp), 2)],
            "wolter_frr_norm_ci95_pct": [round(max(0.0, frr_pct - z_crit * se_frr_pp), 2), round(min(100.0, frr_pct + z_crit * se_frr_pp), 2)],
            "block36_boot_far_se_pct": round(float(np.std(boot_far_pct, ddof=1)), 2),
            "block36_boot_far_ci95_pct": [round(float(np.percentile(boot_far_pct, 2.5)), 2), round(float(np.percentile(boot_far_pct, 97.5)), 2)],
            "block36_boot_frr_se_pct": round(float(np.std(boot_frr_pct, ddof=1)), 2),
            "block36_boot_frr_ci95_pct": [round(float(np.percentile(boot_frr_pct, 2.5)), 2), round(float(np.percentile(boot_frr_pct, 97.5)), 2)],
            "sample_n361_clean": u361["clean"],
            "sample_n361_flawed": u361["flawed"],
            "sample_n361_fa": u361["fa"],
            "sample_n361_fr": u361["fr"],
            "sample_n361_far_pct": u361["far_pct"],
            "sample_n361_frr_pct": u361["frr_pct"],
            "sample_n281_unseen_clean": u281["clean"],
            "sample_n281_unseen_flawed": u281["flawed"],
            "sample_n281_unseen_fa": u281["fa"],
            "sample_n281_unseen_fr": u281["fr"],
            "sample_n281_unseen_far_pct": u281["far_pct"],
            "sample_n281_unseen_frr_pct": u281["frr_pct"],
            "sample_n80_dev_clean": u80["clean"],
            "sample_n80_dev_flawed": u80["flawed"],
            "sample_n80_dev_fa": u80["fa"],
            "sample_n80_dev_fr": u80["fr"],
            "sample_n80_dev_far_pct": u80["far_pct"],
            "sample_n80_dev_frr_pct": u80["frr_pct"],
            "sample_n306_clean": u306["clean"],
            "sample_n306_flawed": u306["flawed"],
            "sample_n306_fa": u306["fa"],
            "sample_n306_fr": u306["fr"],
            "sample_n306_far_pct": u306["far_pct"],
            "sample_n306_frr_pct": u306["frr_pct"],
        }
        internals = {
            "far_pct": far_pct,
            "frr_pct": frr_pct,
            "z_far": z_far,
            "z_frr": z_frr,
            "boot_far_pct": boot_far_pct,
            "boot_frr_pct": boot_frr_pct,
        }
        return summary, internals

    def paired_contrast(int_a: dict, int_b: dict) -> dict:
        d_far = int_a["far_pct"] - int_b["far_pct"]
        d_frr = int_a["frr_pct"] - int_b["frr_pct"]
        z_dfar = int_a["z_far"] - int_b["z_far"]
        z_dfrr = int_a["z_frr"] - int_b["z_frr"]
        se_dfar = math.sqrt(wolter_var_fn(z_dfar)) * 100.0
        se_dfrr = math.sqrt(wolter_var_fn(z_dfrr)) * 100.0
        boot_dfar = int_a["boot_far_pct"] - int_b["boot_far_pct"]
        boot_dfrr = int_a["boot_frr_pct"] - int_b["boot_frr_pct"]
        return {
            "delta_far_pp": round(d_far, 2),
            "delta_far_exact_pp": d_far,
            "wolter_delta_far_se_pp": round(se_dfar, 2),
            "wolter_delta_far_ci95_pp": [round(d_far - t_crit * se_dfar, 2), round(d_far + t_crit * se_dfar, 2)],
            "block36_boot_delta_far_se_pp": round(float(np.std(boot_dfar, ddof=1)), 2),
            "block36_boot_delta_far_ci95_pp": [round(float(np.percentile(boot_dfar, 2.5)), 2), round(float(np.percentile(boot_dfar, 97.5)), 2)],
            "delta_frr_pp": round(d_frr, 2),
            "delta_frr_exact_pp": d_frr,
            "wolter_delta_frr_se_pp": round(se_dfrr, 2),
            "wolter_delta_frr_ci95_pp": [round(d_frr - t_crit * se_dfrr, 2), round(d_frr + t_crit * se_dfrr, 2)],
            "block36_boot_delta_frr_se_pp": round(float(np.std(boot_dfrr, ddof=1)), 2),
            "block36_boot_delta_frr_ci95_pp": [round(float(np.percentile(boot_dfrr, 2.5)), 2), round(float(np.percentile(boot_dfrr, 97.5)), 2)],
        }

    gate_fns = {
        "V0_token_set_membership": lambda r: r["V0_token_set_membership"],
        "V1_scoped_numeric": lambda r: r["V1_scoped_numeric"],
        "V2_fields_only": lambda r: r["V2_fields_only"],
        "V3_panel_anchor": lambda r: r["V3_panel_anchor"],
        "MiniCheck_DeBERTa_RawPipe_050": lambda r: r["minicheck_raw_prob"] >= 0.50,
        "MiniCheck_DeBERTa_Linearized_050": lambda r: r["minicheck_lin_prob"] >= 0.50,
        "MiniCheck_DeBERTa_Linearized_CalJ": lambda r, th=tau_mc_cal_j: r["minicheck_lin_prob"] >= th,
        "MiniCheck_DeBERTa_Linearized_CalMatch": lambda r, th=tau_mc_cal_match: r["minicheck_lin_prob"] >= th,
        "ZeroShot_CrossFamily_LLM_Verifier_Default": lambda r: r["llm_verifier_accept"],
        "ZeroShot_CrossFamily_LLM_Verifier_CalMatch": lambda r, th=tau_lv_cal_match: r["llm_verifier_score"] >= th,
        "LLM_Judge_A_Cached": lambda r: r["llm_judge_a_valid"],
        "V4_full_scope_passage_gate": lambda r: r["V4_full_scope_gate"],
        "V4_arth_delta_passive_gate": lambda r: r["V4_arth_gate"],
        "V4_strict_target_only_gate": lambda r: r["V4_strict_gate"],
    }

    unseen_281_primary = {}
    factual_361 = {}
    factual_int = {}
    strict_361 = {}
    strict_int = {}
    for g_name, g_fn in gate_fns.items():
        unseen_281_primary[g_name] = eval_unseen_281_primary(g_fn, "gold_passage_valid")
        s_f, i_f = eval_complete_frame_361(g_fn, "gold_passage_valid")
        s_s, i_s = eval_complete_frame_361(g_fn, "gold_strict_passage_valid")
        factual_361[g_name] = s_f
        factual_int[g_name] = i_f
        strict_361[g_name] = s_s
        strict_int[g_name] = i_s

    ver_factual_compat = {
        **factual_361,
        f"MiniCheck_DeBERTa_Linearized_Cal_{tau_mc_cal_j:.3f}": factual_361["MiniCheck_DeBERTa_Linearized_CalJ"],
        f"MiniCheck_DeBERTa_Linearized_MatchedFRR_{tau_mc_cal_match:.3f}": factual_361["MiniCheck_DeBERTa_Linearized_CalMatch"],
        f"ZeroShot_CrossFamily_LLM_Verifier_MatchedFRR_{tau_lv_cal_match:.3f}": factual_361["ZeroShot_CrossFamily_LLM_Verifier_CalMatch"],
    }

    paired_factual = {
        "V4_arth_minus_V4": paired_contrast(factual_int["V4_arth_delta_passive_gate"], factual_int["V4_full_scope_passage_gate"]),
        "V4_arth_minus_LLM_Verifier": paired_contrast(factual_int["V4_arth_delta_passive_gate"], factual_int["ZeroShot_CrossFamily_LLM_Verifier_Default"]),
        "V4_arth_minus_LLM_Verifier_CalMatch": paired_contrast(factual_int["V4_arth_delta_passive_gate"], factual_int["ZeroShot_CrossFamily_LLM_Verifier_CalMatch"]),
        "V4_arth_minus_MiniCheck": paired_contrast(factual_int["V4_arth_delta_passive_gate"], factual_int["MiniCheck_DeBERTa_Linearized_050"]),
        "V4_arth_minus_MiniCheck_CalJ": paired_contrast(factual_int["V4_arth_delta_passive_gate"], factual_int["MiniCheck_DeBERTa_Linearized_CalJ"]),
        "V4_arth_minus_MiniCheck_CalMatch": paired_contrast(factual_int["V4_arth_delta_passive_gate"], factual_int["MiniCheck_DeBERTa_Linearized_CalMatch"]),
        "V4_strict_minus_V4": paired_contrast(factual_int["V4_strict_target_only_gate"], factual_int["V4_full_scope_passage_gate"]),
        "V4_strict_minus_V4_arth": paired_contrast(factual_int["V4_strict_target_only_gate"], factual_int["V4_arth_delta_passive_gate"]),
    }

    paired_strict = {
        "V4_strict_minus_V4": paired_contrast(strict_int["V4_strict_target_only_gate"], strict_int["V4_full_scope_passage_gate"]),
        "V4_strict_minus_V4_arth": paired_contrast(strict_int["V4_strict_target_only_gate"], strict_int["V4_arth_delta_passive_gate"]),
        "V4_strict_minus_LLM_Verifier": paired_contrast(strict_int["V4_strict_target_only_gate"], strict_int["ZeroShot_CrossFamily_LLM_Verifier_Default"]),
        "V4_strict_minus_MiniCheck": paired_contrast(strict_int["V4_strict_target_only_gate"], strict_int["MiniCheck_DeBERTa_Linearized_050"]),
    }

    cov_verifiers = {}
    cov_w_map = {r["blind_id"]: pop_cells[r["cell_id"]] / sample_cells_306[r["cell_id"]] for r in rows_306_sub}
    cov_clean_N = math.fsum(cov_w_map[r["blind_id"]] for r in rows_306_sub if r["gold_passage_valid"])
    cov_flawed_N = math.fsum(cov_w_map[r["blind_id"]] for r in rows_306_sub if not r["gold_passage_valid"])

    for g_name, g_fn in gate_fns.items():
        fa_cov = math.fsum(cov_w_map[r["blind_id"]] for r in rows_306_sub if (not r["gold_passage_valid"]) and g_fn(r))
        fr_cov = math.fsum(cov_w_map[r["blind_id"]] for r in rows_306_sub if r["gold_passage_valid"] and (not g_fn(r)))
        acc_55 = sum(1 for r in rows_55_sub if g_fn(r))
        rej_55 = len(rows_55_sub) - acc_55
        far_lo = fa_cov / (cov_flawed_N + rej_55) * 100.0
        far_hi = (fa_cov + acc_55) / (cov_flawed_N + acc_55) * 100.0
        frr_lo = fr_cov / (cov_clean_N + acc_55) * 100.0
        frr_hi = (fr_cov + rej_55) / (cov_clean_N + rej_55) * 100.0
        aud_far = factual_361[g_name]["ht_far_exact_pct"]
        aud_frr = factual_361[g_name]["ht_frr_exact_pct"]
        se_far_361 = factual_361[g_name]["block36_boot_far_se_pct"]
        se_frr_361 = factual_361[g_name]["block36_boot_frr_se_pct"]

        fa_coarse = math.fsum(legacy_coarse_weights_306[r["stratum"]] for r in rows_306_sub if (not r["gold_passage_valid"]) and g_fn(r))
        fr_coarse = math.fsum(legacy_coarse_weights_306[r["stratum"]] for r in rows_306_sub if r["gold_passage_valid"] and (not g_fn(r)))
        clean_coarse = math.fsum(legacy_coarse_weights_306[r["stratum"]] for r in rows_306_sub if r["gold_passage_valid"])
        flaw_coarse = math.fsum(legacy_coarse_weights_306[r["stratum"]] for r in rows_306_sub if not r["gold_passage_valid"])

        cov_verifiers[g_name] = {
            "covered_1673_far_pct": round(fa_cov / cov_flawed_N * 100.0, 2),
            "covered_1673_frr_pct": round(fr_cov / cov_clean_N * 100.0, 2),
            "unsampled_55_accepted_A": acc_55,
            "unsampled_55_rejected_R": rej_55,
            "bounds_type": "conditional_identification_sensitivity_plus_imbens_manski_95ci",
            "plugin_55_bounds_far_pct": [round(far_lo, 2), round(far_hi, 2)],
            "plugin_55_bounds_frr_pct": [round(frr_lo, 2), round(frr_hi, 2)],
            "imbens_manski_ci95_far_pct": imbens_manski_ci95(far_lo, far_hi, se_far_361, se_far_361),
            "imbens_manski_ci95_frr_pct": imbens_manski_ci95(frr_lo, frr_hi, se_frr_361, se_frr_361),
            "audited_361_complete_frame_far_pct": round(aud_far, 2),
            "audited_361_complete_frame_frr_pct": round(aud_frr, 2),
            "legacy_round2_coarse_stratum_far_pct": round(fa_coarse / flaw_coarse * 100.0, 2),
            "legacy_round2_coarse_stratum_frr_pct": round(fr_coarse / clean_coarse * 100.0, 2),
        }

    def disagg_table(subset_rows: list[dict]) -> dict:
        return {
            "n": len(subset_rows),
            "factual_gold_clean": sum(1 for r in subset_rows if r["gold_passage_valid"]),
            "factual_gold_flawed": sum(1 for r in subset_rows if not r["gold_passage_valid"]),
            "strict_gold_clean": sum(1 for r in subset_rows if r["gold_strict_passage_valid"]),
            "strict_gold_flawed": sum(1 for r in subset_rows if not r["gold_strict_passage_valid"]),
            "factual_gold_verifiers": {g_name: unweighted_eval(subset_rows, g_fn, "gold_passage_valid") for g_name, g_fn in gate_fns.items()},
            "strict_gold_verifiers": {g_name: unweighted_eval(subset_rows, g_fn, "gold_strict_passage_valid") for g_name, g_fn in gate_fns.items()},
        }

    disaggregated = {
        "primary_benchmark_split": "strictly_unseen_281",
        "prior_inspected_ids_count": len(rows_80_dev),
        "original_unseen_226_count": len(rows_226_unseen),
        "supplement_qwen55_unseen_count": len(rows_55_sub),
        "total_strictly_unseen_281_count": len(rows_281_unseen),
        "all_audited_361_count": len(rows_361),
        "prior_inspected_ids": sorted(r["blind_id"] for r in rows_80_dev),
        "benchmark_361_ids": sorted(r["blind_id"] for r in rows_361),
        "strictly_unseen_281_ids": sorted(r["blind_id"] for r in rows_281_unseen),
        "primary_unseen_281_post_stratified": unseen_281_primary,
        "dev_inspected_80_h2": disagg_table(rows_80_dev),
        "original_unseen_226": disagg_table(rows_226_unseen),
        "qwen55_unseen_supp": disagg_table(rows_55_sub),
        "strictly_unseen_281": disagg_table(rows_281_unseen),
        "all_361_unweighted": disagg_table(rows_361),
    }

    target_heldout_v4_frr = factual_361["V4_full_scope_passage_gate"]["ht_frr_exact_pct"]
    oracle_grid = [float(f"{k / 1000.0:.3f}") for k in range(10, 991)]

    def post_hoc_oracle_scan(score_key: str) -> dict:
        clean_rows_361 = [r for r in rows_361 if r["gold_passage_valid"]]
        w_clean_361 = math.fsum(r["cell_ipw_weight"] for r in clean_rows_361)
        frr_grid = []
        for t in oracle_grid:
            w_fr = math.fsum(r["cell_ipw_weight"] for r in clean_rows_361 if r[score_key] < t)
            frr_t = (w_fr / w_clean_361 * 100.0) if w_clean_361 > 0 else 0.0
            frr_grid.append((t, frr_t))
        min_d = min(abs(frr_t - target_heldout_v4_frr) for _, frr_t in frr_grid)
        plat = [t for t, frr_t in frr_grid if abs(abs(frr_t - target_heldout_v4_frr) - min_d) <= 1e-12]
        tau_star = plat[len(plat) // 2]
        s_star, _ = eval_complete_frame_361(lambda r, th=tau_star: r[score_key] >= th, "gold_passage_valid")
        return {
            "exploratory_post_hoc_oracle": True,
            "selected_on": "heldout_post_hoc_oracle_scan",
            "raw_tau": tau_star,
            "reported_tau": tau_star,
            "target_heldout_v4_frr_pct": round(target_heldout_v4_frr, 4),
            "realized_heldout_far_pct": s_star["ht_far_pct"],
            "realized_heldout_frr_pct": s_star["ht_frr_pct"],
        }

    def op_entry(name: str, tau_val: float, gate_key: str, mode: str) -> dict:
        m = {
            "far_pct": unseen_281_primary[gate_key]["post_strat_far_exact_pct"],
            "frr_pct": unseen_281_primary[gate_key]["post_strat_frr_exact_pct"],
        }
        return {
            "name": name,
            "verifier": gate_key,
            "selected_on": "calibration_val",
            "mode": mode,
            "raw_tau": tau_val,
            "reported_tau": tau_val,
            "metric_at_raw_tau": m,
            "metric_at_reported_tau": dict(m),
            "heldout_281_unseen_post_strat_far_pct": unseen_281_primary[gate_key]["post_strat_far_pct"],
            "heldout_281_unseen_post_strat_frr_pct": unseen_281_primary[gate_key]["post_strat_frr_pct"],
            "heldout_361_cell_ipw_far_pct": factual_361[gate_key]["ht_far_pct"],
            "heldout_361_cell_ipw_frr_pct": factual_361[gate_key]["ht_frr_pct"],
            "heldout_361_wolter_far_ci95_pct": factual_361[gate_key]["wolter_far_ci95_pct"],
            "heldout_361_wolter_frr_ci95_pct": factual_361[gate_key]["wolter_frr_ci95_pct"],
            "heldout_281_unseen_far_pct": factual_361[gate_key]["sample_n281_unseen_far_pct"],
            "heldout_281_unseen_frr_pct": factual_361[gate_key]["sample_n281_unseen_frr_pct"],
        }

    calibration_locked_section = {
        **cal_info,
        "confirmatory_operating_points": [
            op_entry("MiniCheck_DeBERTa_RawPipe_050", 0.5, "MiniCheck_DeBERTa_RawPipe_050", "fixed_literature_default"),
            op_entry("MiniCheck_DeBERTa_Linearized_050", 0.5, "MiniCheck_DeBERTa_Linearized_050", "fixed_literature_default"),
            op_entry("MiniCheck_DeBERTa_Linearized_CalJ", tau_mc_cal_j, "MiniCheck_DeBERTa_Linearized_CalJ", "calibration_youden_j"),
            op_entry("MiniCheck_DeBERTa_Linearized_CalMatch", tau_mc_cal_match, "MiniCheck_DeBERTa_Linearized_CalMatch", "calibration_frr_locked"),
            op_entry("ZeroShot_CrossFamily_LLM_Verifier_Default", 0.5, "ZeroShot_CrossFamily_LLM_Verifier_Default", "fixed_boolean_default"),
            op_entry("ZeroShot_CrossFamily_LLM_Verifier_CalMatch", tau_lv_cal_match, "ZeroShot_CrossFamily_LLM_Verifier_CalMatch", "calibration_frr_locked"),
        ],
        "exploratory_post_hoc_oracle_operating_points": {
            "minicheck_linearized_heldout_oracle_frr_scan": post_hoc_oracle_scan("minicheck_lin_prob"),
            "llm_verifier_heldout_oracle_frr_scan": post_hoc_oracle_scan("llm_verifier_score"),
        },
    }

    by_stratum = {}
    for st in ("H1_v4_accepted", "H2_v4_rejected_judge_clean", "H3_v4_rejected_judge_flawed"):
        sub = [r for r in rows_361 if r["stratum"] == st]
        by_stratum[st] = {
            "population_N": h_counts[st],
            "n": len(sub),
            "factual_gold_valid": sum(1 for r in sub if r["gold_passage_valid"]),
            "factual_gold_flawed": sum(1 for r in sub if not r["gold_passage_valid"]),
            "factual_gold_valid_pct": round(sum(1 for r in sub if r["gold_passage_valid"]) / len(sub) * 100.0, 2),
            "strict_gold_valid": sum(1 for r in sub if r["gold_strict_passage_valid"]),
            "strict_gold_flawed": sum(1 for r in sub if not r["gold_strict_passage_valid"]),
            "strict_gold_valid_pct": round(sum(1 for r in sub if r["gold_strict_passage_valid"]) / len(sub) * 100.0, 2),
        }

    uncovered_4_cells = {
        make_cell_id("H3_v4_rejected_judge_flawed", "qwen2.5-7b", "L3_correct_16row", cond): pop_cells[
            make_cell_id("H3_v4_rejected_judge_flawed", "qwen2.5-7b", "L3_correct_16row", cond)
        ]
        for cond in ("A", "B", "C", "D")
    }

    payload = {
        "provenance": "author_supervised_dual_llm_adjudicated_gold",
        "ai_assisted": True,
        "verifier_in_tiebreak": False,
        "primary_study1_benchmark": "strictly_unseen_281_quarantining_80_inspected_h2_rows",
        "qwen55_cloned_reason_strings_count": 0,
        "sampling_design": {
            "estimand_scope": "full_population_post_stratified",
            "weighting_method": "cell_post_stratification_N_c_over_n_c",
            "design_unbiased_claimed": False,
            "total_population": len(unb_held),
            "primary_unseen_sample_size": len(rows_281_unseen),
            "quarantined_inspected_h2_size": len(rows_80_dev),
            "sample_size": len(rows_361),
            "n_nonempty_cells": len(pop_cells),
            "uncovered_cells_count": 0,
            "weight_sum": round(math.fsum(r["cell_ipw_weight"] for r in rows_361), 6),
            "strata": {
                st: {
                    "N": h_counts[st],
                    "n": sampled_by_st_361[st],
                    "n_cells": sum(1 for c in pop_cells if c.startswith(st + "|")),
                }
                for st in h_counts
            },
        },
        "minicheck_calibrated_tau_on_val120": tau_mc_cal_j,
        "matched_frr_thresholds": {
            "selection_split": "calibration_val",
            "target_v4_calibration_ipw_frr_pct": cal_info["v4_calibration_reference"]["val_sample_stratum_ipw_frr_pct"],
            "minicheck_linearized_tau": tau_mc_cal_match,
            "llm_verifier_tau": tau_lv_cal_match,
        },
        "two_annotator_iaa_240": iaa_361,
        "two_annotator_iaa_361": iaa_361,
        "two_annotator_iaa_unseen_281": iaa_281_unseen,
        "two_annotator_iaa_original_306": iaa_306,
        "two_annotator_iaa_qwen55_supp": iaa_55,
        "original_306_disagreement_adjudication_ledger": disagreement_ledger_43,
        "qwen55_disagreement_adjudication_ledger": qwen55_disagreement_ledger,
        "gold_breakdown_by_stratum": by_stratum,
        "primary_unseen_281_post_stratified": unseen_281_primary,
        "horvitz_thompson_and_sample_verifier_comparison": ver_factual_compat,
        "strict_target_only_horvitz_thompson_comparison": strict_361,
        "complete_frame_361_cell_ipw": {
            "total_population_N": len(unb_held),
            "sample_size_n": len(rows_361),
            "n_nonempty_cells": len(pop_cells),
            "uncovered_cells_count": 0,
            "weight_sum": math.fsum(r["cell_ipw_weight"] for r in rows_361),
            "min_cell_weight": round(min(r["cell_ipw_weight"] for r in rows_361), 6),
            "max_cell_weight": round(max(r["cell_ipw_weight"] for r in rows_361), 6),
            "population_cells": dict(sorted(pop_cells.items())),
            "sample_cells": dict(sorted(sample_cells_361.items())),
            "cell_weights": {cid: pop_cells[cid] / sample_cells_361[cid] for cid in sorted(pop_cells)},
            "sampled_rows_for_verify_analysis": [
                {"id": r["blind_id"], "cell_id": r["cell_id"], "weight": r["cell_ipw_weight"]}
                for r in rows_361
            ],
            "factual_gold_verifiers": factual_361,
            "strict_target_only_gold_verifiers": strict_361,
        },
        "covered_subpopulation_306_and_plugin_bounds": {
            "estimand_scope": "covered_subpopulation_only",
            "covered_population_N": 1673,
            "uncovered_population_N": 55,
            "sample_size_n": 306,
            "n_covered_cells": len(sample_cells_306),
            "uncovered_cells": uncovered_4_cells,
            "covered_weighted_clean_N": round(cov_clean_N, 4),
            "covered_weighted_flawed_N": round(cov_flawed_N, 4),
            "audited_55_qwen_l3_gold_summary": {
                "n": len(rows_55_sub),
                "factual_gold_valid": sum(1 for r in rows_55_sub if r["gold_passage_valid"]),
                "factual_gold_flawed": sum(1 for r in rows_55_sub if not r["gold_passage_valid"]),
                "strict_gold_valid": sum(1 for r in rows_55_sub if r["gold_strict_passage_valid"]),
                "strict_gold_flawed": sum(1 for r in rows_55_sub if not r["gold_strict_passage_valid"]),
            },
            "verifiers": cov_verifiers,
        },
        "singleton_variance_and_paired_cis": {
            "wolter_collapsed_strata_design": wolter_meta,
            "cluster_bootstrap_design": {
                "cluster_unit": "group_block",
                "n_blocks": len(blocks_sorted),
                "n_resamples": BOOT_RESAMPLES,
                "seed": BOOT_SEED,
            },
            "factual_gold_gates": {
                k: {
                    "far_pct": v["ht_far_pct"],
                    "wolter_far_se_pct": v["wolter_far_se_pct"],
                    "wolter_far_ci95_pct": v["wolter_far_ci95_pct"],
                    "block36_boot_far_se_pct": v["block36_boot_far_se_pct"],
                    "block36_boot_far_ci95_pct": v["block36_boot_far_ci95_pct"],
                    "frr_pct": v["ht_frr_pct"],
                    "wolter_frr_se_pct": v["wolter_frr_se_pct"],
                    "wolter_frr_ci95_pct": v["wolter_frr_ci95_pct"],
                    "block36_boot_frr_se_pct": v["block36_boot_frr_se_pct"],
                    "block36_boot_frr_ci95_pct": v["block36_boot_frr_ci95_pct"],
                }
                for k, v in factual_361.items()
            },
            "strict_gold_gates": {
                k: {
                    "far_pct": v["ht_far_pct"],
                    "wolter_far_se_pct": v["wolter_far_se_pct"],
                    "wolter_far_ci95_pct": v["wolter_far_ci95_pct"],
                    "block36_boot_far_se_pct": v["block36_boot_far_se_pct"],
                    "block36_boot_far_ci95_pct": v["block36_boot_far_ci95_pct"],
                    "frr_pct": v["ht_frr_pct"],
                    "wolter_frr_se_pct": v["wolter_frr_se_pct"],
                    "wolter_frr_ci95_pct": v["wolter_frr_ci95_pct"],
                    "block36_boot_frr_se_pct": v["block36_boot_frr_se_pct"],
                    "block36_boot_frr_ci95_pct": v["block36_boot_frr_ci95_pct"],
                }
                for k, v in strict_361.items()
            },
            "paired_gate_contrasts_factual_gold": paired_factual,
            "paired_gate_contrasts_strict_gold": paired_strict,
        },
        "disaggregated_80_vs_281_unseen": disaggregated,
        "calibration_locked_verifier_comparison": calibration_locked_section,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    (GOLD_V5_DIR / "study1_gold_361_v5.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    s1_reader_payload = {
        "benchmark_id": "study1_361_reconciled_gold_v5",
        "provenance": "author_supervised_dual_llm_adjudicated_gold",
        "ai_assisted": True,
        "verifier_in_tiebreak": False,
        "primary_study1_benchmark": "strictly_unseen_281_quarantining_80_inspected_h2_rows",
        "qwen55_cloned_reason_strings_count": 0,
        "two_annotator_iaa_361": iaa_361,
        "two_annotator_iaa_unseen_281": iaa_281_unseen,
        "two_annotator_iaa_original_306": iaa_306,
        "two_annotator_iaa_qwen55_supp": iaa_55,
        "original_306_disagreement_adjudication_ledger": disagreement_ledger_43,
        "qwen55_disagreement_adjudication_ledger": qwen55_disagreement_ledger,
        "rows": csv_361_rows,
    }
    (GOLD_V5_DIR / "study1_361_reconciled_gold_v5.json").write_text(
        json.dumps(s1_reader_payload, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=EVIDENCE / "external-verifier-and-240-audit-v4.json")
    args = parser.parse_args()
    res = recompute_306_gold_and_ht(args.out)
    print(json.dumps({
        "provenance": res["provenance"],
        "iaa_361": res["two_annotator_iaa_361"],
        "iaa_unseen_281": res["two_annotator_iaa_unseen_281"],
        "iaa_qwen55": res["two_annotator_iaa_qwen55_supp"],
        "primary_unseen_281_v4": res["primary_unseen_281_post_stratified"]["V4_full_scope_passage_gate"],
        "primary_unseen_281_v4_arth": res["primary_unseen_281_post_stratified"]["V4_arth_delta_passive_gate"],
        "primary_unseen_281_llm_ver_cal": res["primary_unseen_281_post_stratified"]["ZeroShot_CrossFamily_LLM_Verifier_CalMatch"],
    }, indent=2))


if __name__ == "__main__":
    main()
