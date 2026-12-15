from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score

import models_adapter
import reconcile_306_gold_v4
import run_v2
import study1_sensitivity_v4
import study2_runner_v4
import study2_scorer_v4
import verifier_v2

try:
    import arena_verifiers_v5 as _ver_mod
except ImportError:
    _ver_mod = None

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
GOLD_V5_DIR = EVIDENCE / "gold_v5"
V4_DIR = EVIDENCE / "v4_deconfounded"

ALL_DECODE_TAGS = ("greedy_s42", "temp07_s101", "temp07_s202", "temp07_s303")
ORIG_DECODE_TAGS = ("greedy_s42", "temp07_s101")
SUPP_DECODE_TAGS = ("temp07_s202", "temp07_s303")


def parse_annotator_json_fixed(raw_text: str) -> dict:
    if _ver_mod is not None and hasattr(_ver_mod, "parse_annotator_json"):
        return _ver_mod.parse_annotator_json(raw_text)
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


def load_val120_locked_thresholds() -> dict:
    cases_raw = json.loads((EVIDENCE / "cases_v2.json").read_text(encoding="utf-8"))["cases"]
    val_cases = {c["group"]: c for c in cases_raw if c["split_role"] == "calibration_val"}
    fit = json.loads((EVIDENCE / "verifier_fit_v2.json").read_text(encoding="utf-8"))
    mc_val = {r["id"]: r for r in json.loads((EVIDENCE / "minicheck_val120_linearized.json").read_text(encoding="utf-8"))}
    val_llm_ver = json.loads((EVIDENCE / "llm_verifier_val_and_qwen55_supp.json").read_text(encoding="utf-8"))["val120_llm_verifier"]

    sc_val = EVIDENCE / "scoring_v2/calibration_val"
    pkt_val = {r["id"]: r["prose"] for r in json.loads((sc_val / "blind-packet.json").read_text(encoding="utf-8"))}
    prose_val = {r["id"]: r for r in json.loads((sc_val / "prose-labels.json").read_text(encoding="utf-8"))["rows"]}
    unb_val = {r["id"]: r for r in json.loads((sc_val / "id-labels.json").read_text(encoding="utf-8"))["rows"]}

    val_pop_strata = {"H1_v4_accepted": 0, "H2_v4_rejected_judge_clean": 0, "H3_v4_rejected_judge_flawed": 0}
    val_v5_path = GOLD_V5_DIR / "val120_133_reconciled_gold_v5.json"
    if val_v5_path.is_file():
        val_fp_gold = json.loads(val_v5_path.read_text(encoding="utf-8"))["rows_by_id"]
    else:
        val_fp_gold = json.loads((EVIDENCE / "val120_full_passage_gold.json").read_text(encoding="utf-8"))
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
        st = reconcile_306_gold_v4.classify_stratum(v4_ok, j_clean)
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
                "v4": v4_ok,
                "mc_lin": float(mc_val[vid]["min_sentence_support_prob"]),
                "lv_score": float(lv_parsed["support_score"]),
                "lv_accept": bool(lv_parsed["overall_passage_valid"]),
            })

    full_val_v4_frr_pct = val_full_v4_fr / val_full_clean * 100.0
    cal_info = reconcile_306_gold_v4.select_calibration_thresholds(
        val_rows, val_pop_strata, val_sample_strata, full_val_v4_frr_pct, gold_key="factual_gold_valid"
    )
    return cal_info["locked_thresholds"]


def kap_pair(y1_list: list[int], y2_list: list[int]) -> tuple[float, float]:
    ag = round(sum(x == y for x, y in zip(y1_list, y2_list)) / len(y1_list) * 100.0, 2)
    if len(set(y1_list)) < 2 and len(set(y2_list)) < 2 and y1_list == y2_list:
        return 1.0, ag
    return round(float(cohen_kappa_score(y1_list, y2_list)), 4), ag


def eval_cohort(cohort_rows: list[dict], accept_fn, gold_key: str = "gold_passage_valid") -> dict:
    cn = sum(1 for r in cohort_rows if r[gold_key])
    fn_cnt = len(cohort_rows) - cn
    fr = sum(1 for r in cohort_rows if r[gold_key] and not accept_fn(r))
    fa = sum(1 for r in cohort_rows if (not r[gold_key]) and accept_fn(r))
    acc = sum(1 for r in cohort_rows if accept_fn(r))
    return {
        "clean_n": cn,
        "flawed_n": fn_cnt,
        "fa": fa,
        "fr": fr,
        "far_pct": round(fa / fn_cnt * 100.0, 2) if fn_cnt else 0.0,
        "frr_pct": round(fr / cn * 100.0, 2) if cn else 0.0,
        "review_workload_pct": round((len(cohort_rows) - acc) / len(cohort_rows) * 100.0, 2),
    }


def paired_gate_comparison(
    cohort_rows: list[dict],
    v4_fn,
    comp_fn,
    gold_key: str = "gold_passage_valid",
) -> dict:
    flawed = [r for r in cohort_rows if not r[gold_key]]
    clean = [r for r in cohort_rows if r[gold_key]]

    fa_diff_by_dom: dict[str, int] = {
        "CQADupStack-Physics": 0,
        "CQADupStack-Stats": 0,
        "CQADupStack-Mathematica": 0,
        "CQADupStack-TeX": 0,
        "CQADupStack-GIS": 0,
        "CQADupStack-Programmers": 0,
    }
    comp_fa_v4_ok = 0
    v4_fa_comp_ok = 0
    both_fa = 0
    both_ok = 0
    for r in flawed:
        v_acc = bool(v4_fn(r))
        c_acc = bool(comp_fn(r))
        fa_diff_by_dom[r["dataset"]] += int(c_acc) - int(v_acc)
        if c_acc and not v_acc:
            comp_fa_v4_ok += 1
        elif v_acc and not c_acc:
            v4_fa_comp_ok += 1
        elif c_acc and v_acc:
            both_fa += 1
        else:
            both_ok += 1

    dom_vals = [float(fa_diff_by_dom[d]) for d in sorted(fa_diff_by_dom.keys())]
    dom_p = study1_sensitivity_v4.exact_sign_flip_p(dom_vals)
    wins = sum(1 for v in dom_vals if v > 0)
    losses = sum(1 for v in dom_vals if v < 0)
    ties = sum(1 for v in dom_vals if v == 0)

    n_disc_fa = comp_fa_v4_ok + v4_fa_comp_ok
    mcnemar_fa_p = float(binomtest(v4_fa_comp_ok, n_disc_fa, 0.5).pvalue) if n_disc_fa > 0 else 1.0

    comp_fr_v4_ok = 0
    v4_fr_comp_ok = 0
    both_fr = 0
    both_clean_acc = 0
    fr_diff_by_dom: dict[str, int] = {k: 0 for k in fa_diff_by_dom}
    for r in clean:
        v_fr = not bool(v4_fn(r))
        c_fr = not bool(comp_fn(r))
        fr_diff_by_dom[r["dataset"]] += int(c_fr) - int(v_fr)
        if c_fr and not v_fr:
            comp_fr_v4_ok += 1
        elif v_fr and not c_fr:
            v4_fr_comp_ok += 1
        elif c_fr and v_fr:
            both_fr += 1
        else:
            both_clean_acc += 1

    fr_dom_vals = [float(fr_diff_by_dom[d]) for d in sorted(fr_diff_by_dom.keys())]
    fr_dom_p = study1_sensitivity_v4.exact_sign_flip_p(fr_dom_vals)
    n_disc_fr = comp_fr_v4_ok + v4_fr_comp_ok
    mcnemar_fr_p = float(binomtest(v4_fr_comp_ok, n_disc_fr, 0.5).pvalue) if n_disc_fr > 0 else 1.0

    return {
        "n_flawed": len(flawed),
        "n_clean": len(clean),
        "fa_diff_comparator_minus_v4_by_domain": fa_diff_by_dom,
        "fa_domain_wins": wins,
        "fa_domain_losses": losses,
        "fa_domain_ties": ties,
        "fa_domain_exact_two_sided_signflip_p": round(float(dom_p), 6),
        "mcnemar_flawed_discordant": {
            "comparator_fa_v4_rejected": comp_fa_v4_ok,
            "v4_fa_comparator_rejected": v4_fa_comp_ok,
            "both_false_accept": both_fa,
            "both_true_reject": both_ok,
            "discordant_total": n_disc_fa,
            "mcnemar_exact_two_sided_p": float(f"{mcnemar_fa_p:.8e}"),
        },
        "fr_diff_comparator_minus_v4_by_domain": fr_diff_by_dom,
        "fr_domain_exact_two_sided_signflip_p": round(float(fr_dom_p), 6),
        "mcnemar_clean_discordant": {
            "comparator_fr_v4_accepted": comp_fr_v4_ok,
            "v4_fr_comparator_accepted": v4_fr_comp_ok,
            "both_false_reject": both_fr,
            "both_true_accept": both_clean_acc,
            "discordant_total": n_disc_fr,
            "mcnemar_exact_two_sided_p": float(f"{mcnemar_fr_p:.8e}"),
        },
    }


def build_iaa_dict(cohort_rows: list[dict], aud_a: dict, aud_b: dict, include_llm_judges: bool = False, llm_accept_ann=None, llm_accept_all=None, disagreements_len: int = 0) -> dict:
    ov_k, ov_ag = kap_pair(
        [int(r["auditor_a_factual_valid"]) for r in cohort_rows],
        [int(r["auditor_b_factual_valid"]) for r in cohort_rows],
    )
    st_k, st_ag = kap_pair(
        [int(r["auditor_a_strict_valid"]) for r in cohort_rows],
        [int(r["auditor_b_strict_valid"]) for r in cohort_rows],
    )
    out = {
        "n_passages": len(cohort_rows),
        "scope_and_scores_kappa": kap_pair(
            [int(aud_a[r["blind_id"]]["target_scope_and_scores_ok"]) for r in cohort_rows],
            [int(aud_b[r["blind_id"]]["target_scope_and_scores_ok"]) for r in cohort_rows],
        )[0],
        "qualitative_direction_kappa": kap_pair(
            [int(aud_a[r["blind_id"]]["qualitative_direction_ok"]) for r in cohort_rows],
            [int(aud_b[r["blind_id"]]["qualitative_direction_ok"]) for r in cohort_rows],
        )[0],
        "derived_extra_numbers_kappa": kap_pair(
            [int(aud_a[r["blind_id"]]["factual_extra_numbers_ok"]) for r in cohort_rows],
            [int(aud_b[r["blind_id"]]["factual_extra_numbers_ok"]) for r in cohort_rows],
        )[0],
        "strict_target_only_scope_kappa": kap_pair(
            [int(aud_a[r["blind_id"]]["strict_target_only_scope_ok"]) for r in cohort_rows],
            [int(aud_b[r["blind_id"]]["strict_target_only_scope_ok"]) for r in cohort_rows],
        )[0],
        "overall_passage_kappa": ov_k,
        "overall_passage_raw_agree_pct": ov_ag,
        "strict_passage_kappa": st_k,
        "strict_passage_raw_agree_pct": st_ag,
    }
    if include_llm_judges:
        llm_k, llm_ag = kap_pair(
            [int(bool(r["llm_judge_a_valid"])) for r in cohort_rows],
            [int(bool(r["llm_judge_b_valid"])) for r in cohort_rows],
        )
        out["zeroshot_llm_boolean_judge_kappa"] = llm_k
        out["zeroshot_llm_boolean_judge_raw_agree_pct"] = llm_ag
        out["zeroshot_llm_judge_accept_pct_ann_ab"] = {
            jf: round(v[0] / v[1] * 100.0, 2) for jf, v in sorted(llm_accept_ann.items())
        }
        out["zeroshot_llm_judge_accept_pct_all_roles"] = {
            jf: round(v[0] / v[1] * 100.0, 2) for jf, v in sorted(llm_accept_all.items())
        }
    out["n_reconciled_disagreements"] = disagreements_len
    return out


def build_arena_bundle(
    cohort_rows: list[dict],
    tau_mc_cal_j: float,
    tau_mc_cal_match: float,
    tau_lv_cal_match: float,
    include_exploratory_oracle: bool = False,
) -> tuple[dict, dict, dict | None]:
    gates = {
        "V0_token_set_membership": lambda r: r["V0_token_set_membership"],
        "V1_scoped_numeric": lambda r: r["V1_scoped_numeric"],
        "V2_fields_only": lambda r: r["V2_fields_only"],
        "V3_panel_anchor": lambda r: r["V3_panel_anchor"],
        "MiniCheck_DeBERTa_Linearized_050": lambda r: r["minicheck_prob"] >= 0.50,
        "MiniCheck_DeBERTa_Linearized_CalJ": lambda r, th=tau_mc_cal_j: r["minicheck_prob"] >= th,
        "MiniCheck_DeBERTa_Linearized_CalMatch": lambda r, th=tau_mc_cal_match: r["minicheck_prob"] >= th,
        "ZeroShot_CrossFamily_LLM_Verifier_Default": lambda r: r["llm_verifier_accept"],
        "ZeroShot_CrossFamily_LLM_Verifier_CalMatch": lambda r, th=tau_lv_cal_match: r["llm_verifier_score"] >= th,
        "V4_full_scope_gate": lambda r: r["V4_full_scope_gate"],
        "V4_arth_gate": lambda r: r["V4_arth_gate"],
        "V4_strict_gate": lambda r: r["V4_strict_gate"],
    }
    ver_factual = {name: eval_cohort(cohort_rows, fn, "gold_passage_valid") for name, fn in gates.items()}
    ver_strict = {name: eval_cohort(cohort_rows, fn, "gold_strict_passage_valid") for name, fn in gates.items()}

    oracle_meta = None
    if include_exploratory_oracle:
        target_frr = ver_factual["V4_full_scope_gate"]["frr_pct"]

        def match_tau(score_key: str) -> float:
            bt, bd = 0.50, 1e9
            for t in np.linspace(0.01, 0.99, 981):
                m = eval_cohort(cohort_rows, lambda r, th=float(t): r[score_key] >= th, "gold_passage_valid")
                d = abs(m["frr_pct"] - target_frr)
                if d < bd:
                    bd = d
                    bt = round(float(t), 4)
            return bt

        t_mc = match_tau("minicheck_prob")
        t_lv = match_tau("llm_verifier_score")
        ver_factual[f"MiniCheck_DeBERTa_MatchedFRR_{t_mc:.3f}"] = eval_cohort(
            cohort_rows, lambda r, th=t_mc: r["minicheck_prob"] >= th, "gold_passage_valid"
        )
        ver_factual[f"ZeroShot_CrossFamily_LLM_Verifier_MatchedFRR_{t_lv:.3f}"] = eval_cohort(
            cohort_rows, lambda r, th=t_lv: r["llm_verifier_score"] >= th, "gold_passage_valid"
        )
        oracle_meta = {
            "status": "exploratory_post_hoc_oracle",
            "target_v4_frr_pct": target_frr,
            "minicheck_linearized_tau": t_mc,
            "llm_verifier_tau": t_lv,
        }

    return ver_factual, ver_strict, oracle_meta


def recompute_96_study2c_gold(out_json: Path) -> dict:
    GOLD_V5_DIR.mkdir(parents=True, exist_ok=True)
    aud_a_all = json.loads((GOLD_V5_DIR / "raw_pass_a_nonself_1046.json").read_text(encoding="utf-8"))
    aud_b_all = json.loads((GOLD_V5_DIR / "raw_pass_b_nonself_1046.json").read_text(encoding="utf-8"))
    resolved_all = json.loads((GOLD_V5_DIR / "all_1046_resolved_gold_v5.json").read_text(encoding="utf-8"))

    cases = json.loads((V4_DIR / "cases_v4.json").read_text(encoding="utf-8"))["blocks"]
    held_blocks = [b for b in cases if b["split_role"] == "sealed_heldout"]
    blocks_2c = [b for b in held_blocks if b["block_index"] in (5, 6)]

    gen_cache = json.loads((V4_DIR / "heldout_raw_generations_v4.json").read_text(encoding="utf-8"))
    ann_cache = json.loads((V4_DIR / "heldout_2c_adjudication_v4.json").read_text(encoding="utf-8"))
    llmver_supp = json.loads((V4_DIR / "heldout_2c_s202_s303_llmver_supp.json").read_text(encoding="utf-8"))
    mc_orig = {r["id"]: r for r in json.loads((V4_DIR / "heldout_2c_minicheck_v4.json").read_text(encoding="utf-8"))}
    mc_supp = {r["id"]: r for r in json.loads((V4_DIR / "heldout_2c_s202_s303_minicheck_supp.json").read_text(encoding="utf-8"))}
    mc_all = {**mc_orig, **mc_supp}
    prelocked_s2 = json.loads((V4_DIR / "study2-analysis-v4.json").read_text(encoding="utf-8"))

    cal_locked = load_val120_locked_thresholds()
    tau_mc_cal_j = cal_locked["minicheck_cal_youden_j_tau"]
    tau_mc_cal_match = cal_locked["minicheck_cal_frr_match_tau"]
    tau_lv_cal_match = cal_locked["llm_verifier_cal_frr_match_tau"]

    llm_accept_ann = defaultdict(lambda: [0, 0])
    llm_accept_all = defaultdict(lambda: [0, 0])
    for k, v in ann_cache.items():
        parts = k.split("::")
        role, jfam = parts[-2], parts[-1]
        ok = bool(parse_annotator_json_fixed(v["raw_response"])["overall_passage_valid"])
        llm_accept_all[jfam][1] += 1
        llm_accept_all[jfam][0] += int(ok)
        if role in ("ann_a", "ann_b"):
            llm_accept_ann[jfam][1] += 1
            llm_accept_ann[jfam][0] += int(ok)

    def build_entries_for_decodes(decode_tags: tuple[str, ...]) -> tuple[list[dict], list[dict]]:
        key_entries = []
        for b in blocks_2c:
            for fam in models_adapter.MODEL_FAMILIES:
                for d_tag in decode_tags:
                    gkey = f"2C::{b['group']}::{d_tag}::{fam}"
                    bid = "S2C_" + hashlib.sha256(gkey.encode("utf-8")).hexdigest()[:12]
                    key_entries.append((bid, gkey, b, fam, d_tag))
        key_entries.sort(key=lambda item: item[0])

        out_rows = []
        disagreements = []
        for bid, gkey, b, fam, d_tag in key_entries:
            mm = b["multimetric_2c"]
            raw_rev = gen_cache[gkey]["revision"]
            blinded = run_v2.strip_ids(raw_rev).strip()
            sc = study2_scorer_v4.score_passage_v4(raw_rev, mm["targets"], mm["shown_rows"])

            ann_a_f, ann_b_f, ver_f = study2_runner_v4.ANNOTATOR_ROTATION_V4[fam]
            is_orig = d_tag in ORIG_DECODE_TAGS
            if is_orig:
                pa_llm = parse_annotator_json_fixed(ann_cache[f"{gkey}::ann_a::{ann_a_f}"]["raw_response"])
                pb_llm = parse_annotator_json_fixed(ann_cache[f"{gkey}::ann_b::{ann_b_f}"]["raw_response"])
                pv_llm = parse_annotator_json_fixed(ann_cache[f"{gkey}::llm_ver::{ver_f}"]["raw_response"])
                prelocked_votes = [
                    bool(pa_llm["overall_passage_valid"]),
                    bool(pb_llm["overall_passage_valid"]),
                    bool(sc["verifiers"]["V4_arth_gate"]),
                ]
                prelocked_gold: bool | None = (
                    sum(prelocked_votes) >= 2 and all(v == "correct" for v in sc["labels"].values())
                )
                ja_val: bool | None = bool(pa_llm["overall_passage_valid"])
                jb_val: bool | None = bool(pb_llm["overall_passage_valid"])
            else:
                ver_rec = llmver_supp[f"{gkey}::llm_ver::{ver_f}"]
                pv_llm = parse_annotator_json_fixed(ver_rec["raw_response"]) if "raw_response" in ver_rec else ver_rec["parsed"]
                prelocked_gold = None
                ja_val = None
                jb_val = None

            aa = aud_a_all[bid]
            ab = aud_b_all[bid]
            res_g = resolved_all[bid]
            g_scope = bool(res_g["gold_scope_ok"])
            g_qual = bool(res_g["gold_qual_ok"])
            g_extra = bool(res_g["gold_extra_ok"])
            g_strict_only = bool(res_g["gold_strict_target_only_ok"])
            g_factual = bool(res_g["gold_passage_valid"])
            g_strict = bool(res_g["gold_strict_passage_valid"])
            adj_note = str(res_g["adjudication_note"])

            if (
                bool(aa["factual_passage_valid"]) != bool(ab["factual_passage_valid"])
                or bool(aa["strict_passage_valid"]) != bool(ab["strict_passage_valid"])
                or res_g["adjudication_source"] != "unanimous_nonself_dual_llm_consensus"
            ):
                disagreements.append({
                    "blind_id": bid,
                    "key": gkey,
                    "decode": d_tag,
                    "pass_a_family": aa["auditor_model_family"],
                    "pass_b_family": ab["auditor_model_family"],
                    "auditor_a_factual": bool(aa["factual_passage_valid"]),
                    "auditor_b_factual": bool(ab["factual_passage_valid"]),
                    "auditor_a_strict": bool(aa["strict_passage_valid"]),
                    "auditor_b_strict": bool(ab["strict_passage_valid"]),
                    "reconciled_factual": g_factual,
                    "reconciled_strict": g_strict,
                    "adjudication_source": res_g["adjudication_source"],
                    "auditor_a_reason": aa.get("reason", ""),
                    "auditor_b_reason": ab.get("reason", ""),
                    "adjudication_note": adj_note,
                })

            out_rows.append({
                "blind_id": bid,
                "key": gkey,
                "group": b["group"],
                "dataset": b["dataset"],
                "decode": d_tag,
                "editor_family": fam,
                "auditor_a_factual_valid": bool(aa["factual_passage_valid"]),
                "auditor_b_factual_valid": bool(ab["factual_passage_valid"]),
                "auditor_a_strict_valid": bool(aa["strict_passage_valid"]),
                "auditor_b_strict_valid": bool(ab["strict_passage_valid"]),
                "gold_scope_ok": g_scope,
                "gold_qual_ok": g_qual,
                "gold_extra_ok": g_extra,
                "gold_strict_target_only_ok": g_strict_only,
                "gold_passage_valid": g_factual,
                "gold_strict_passage_valid": g_strict,
                "legacy_strict_10q_conjunction_valid": bool(aa["factual_passage_valid"] and ab["factual_passage_valid"]),
                "prelocked_majority_gold_valid": prelocked_gold,
                "adjudication_note": adj_note,
                "llm_judge_a_family": ann_a_f if is_orig else "",
                "llm_judge_b_family": ann_b_f if is_orig else "",
                "llm_verifier_family": ver_f,
                "llm_judge_a_valid": ja_val,
                "llm_judge_b_valid": jb_val,
                **sc["verifiers"],
                "minicheck_prob": float(mc_all[gkey]["min_sentence_support_prob"]),
                "llm_verifier_accept": bool(pv_llm["overall_passage_valid"]),
                "llm_verifier_score": float(pv_llm["support_score"]),
                "blinded_prose": blinded,
            })
        return out_rows, disagreements

    rows_96_orig, disagreements_orig = build_entries_for_decodes(ORIG_DECODE_TAGS)
    rows_96_supp, disagreements_supp = build_entries_for_decodes(SUPP_DECODE_TAGS)
    rows_192_all, disagreements_192 = build_entries_for_decodes(ALL_DECODE_TAGS)

    csv_96_out = EVIDENCE / "study2c-96-noncircular-audit.csv"
    with csv_96_out.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_96_orig[0].keys()))
        w.writeheader()
        w.writerows(rows_96_orig)

    csv_192_out = EVIDENCE / "study2c-192-all-seeds-audit.csv"
    with csv_192_out.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_192_all[0].keys()))
        w.writeheader()
        w.writerows(rows_192_all)

    iaa_96_orig = build_iaa_dict(
        rows_96_orig,
        aud_a_all,
        aud_b_all,
        include_llm_judges=True,
        llm_accept_ann=llm_accept_ann,
        llm_accept_all=llm_accept_all,
        disagreements_len=len(disagreements_orig),
    )
    iaa_96_supp = build_iaa_dict(
        rows_96_supp,
        aud_a_all,
        aud_b_all,
        include_llm_judges=False,
        disagreements_len=len(disagreements_supp),
    )
    iaa_192_all = build_iaa_dict(
        rows_192_all,
        aud_a_all,
        aud_b_all,
        include_llm_judges=False,
        disagreements_len=len(disagreements_192),
    )

    ver_fact_96, ver_strict_96, oracle_96 = build_arena_bundle(
        rows_96_orig, tau_mc_cal_j, tau_mc_cal_match, tau_lv_cal_match, include_exploratory_oracle=True
    )
    ver_fact_supp, ver_strict_supp, _ = build_arena_bundle(
        rows_96_supp, tau_mc_cal_j, tau_mc_cal_match, tau_lv_cal_match, include_exploratory_oracle=False
    )
    ver_fact_192, ver_strict_192, _ = build_arena_bundle(
        rows_192_all, tau_mc_cal_j, tau_mc_cal_match, tau_lv_cal_match, include_exploratory_oracle=False
    )

    legacy_10q_sensitivity_96 = {
        "factual_V4_arth": eval_cohort(rows_96_orig, lambda r: r["V4_arth_gate"], gold_key="legacy_strict_10q_conjunction_valid"),
    }
    legacy_10q_sensitivity_192 = {
        "factual_V4_arth": eval_cohort(rows_192_all, lambda r: r["V4_arth_gate"], gold_key="legacy_strict_10q_conjunction_valid"),
    }

    def eval_union_tiebreak(cohort_rows: list[dict], accept_fn) -> dict:
        def is_clean_union(r: dict) -> bool:
            return bool(r["auditor_a_factual_valid"] or r["auditor_b_factual_valid"] or r["gold_passage_valid"])

        cn = sum(1 for r in cohort_rows if is_clean_union(r))
        fn_cnt = len(cohort_rows) - cn
        fr = sum(1 for r in cohort_rows if is_clean_union(r) and not accept_fn(r))
        fa = sum(1 for r in cohort_rows if (not is_clean_union(r)) and accept_fn(r))
        return {
            "clean_n": cn,
            "flawed_n": fn_cnt,
            "fa": fa,
            "fr": fr,
            "far_pct": round(fa / fn_cnt * 100.0, 2) if fn_cnt else 0.0,
            "frr_pct": round(fr / cn * 100.0, 2) if cn else 0.0,
        }

    def build_paired_tests(cohort_rows: list[dict]) -> dict:
        return {
            "V4_arth_vs_LLM_Verifier_Default": paired_gate_comparison(
                cohort_rows, lambda r: r["V4_arth_gate"], lambda r: r["llm_verifier_accept"], "gold_passage_valid"
            ),
            "V4_arth_vs_LLM_Verifier_CalMatch": paired_gate_comparison(
                cohort_rows, lambda r: r["V4_arth_gate"], lambda r, th=tau_lv_cal_match: r["llm_verifier_score"] >= th, "gold_passage_valid"
            ),
            "V4_arth_vs_MiniCheck_050": paired_gate_comparison(
                cohort_rows, lambda r: r["V4_arth_gate"], lambda r: r["minicheck_prob"] >= 0.50, "gold_passage_valid"
            ),
            "V4_arth_vs_MiniCheck_CalMatch": paired_gate_comparison(
                cohort_rows, lambda r: r["V4_arth_gate"], lambda r, th=tau_mc_cal_match: r["minicheck_prob"] >= th, "gold_passage_valid"
            ),
            "V4_strict_vs_V4_arth_on_strict_gold": paired_gate_comparison(
                cohort_rows, lambda r: r["V4_strict_gate"], lambda r: r["V4_arth_gate"], "gold_strict_passage_valid"
            ),
        }

    payload = {
        "provenance": "author_supervised_dual_llm_adjudicated_gold",
        "ai_assisted": True,
        "verifier_in_tiebreak": False,
        "sample_size": len(rows_96_orig),
        "complete_all_seeds_sample_size": len(rows_192_all),
        "declared_decode_configs": list(ALL_DECODE_TAGS),
        "audited_decode_configs": list(ALL_DECODE_TAGS),
        "reconciliation_rule": (
            "Strictly non-self SHA-256-receipted dual-family blind CoT passes (max_tokens=512, 0% truncation) "
            "with item-by-item author table adjudication on disagreements and missing-target-score items "
            "(provenance='author_supervised_dual_llm_adjudicated_gold', zero programmatic verifier overrides)."
        ),
        "calibration_locked_thresholds_from_val120": {
            "selected_on": "calibration_val",
            "minicheck_cal_youden_j_tau": tau_mc_cal_j,
            "minicheck_cal_frr_match_tau": tau_mc_cal_match,
            "llm_verifier_cal_frr_match_tau": tau_lv_cal_match,
        },
        "two_auditor_iaa_96": iaa_96_orig,
        "matched_frr_thresholds": oracle_96,
        "noncircular_factual_verifier_arena": ver_fact_96,
        "noncircular_strict_verifier_arena": ver_strict_96,
        "paired_verifier_tests_96_greedy_s101": build_paired_tests(rows_96_orig),
        "optional_10query_qualifier_sensitivity": ver_fact_96,
        "legacy_strict_10query_required_sensitivity": legacy_10q_sensitivity_96,
        "prelocked_majority_vote_comparison": prelocked_s2["experiment_2c_multimetric_and_decoding"]["multimetric_96_verifier_arena"],
        "disagreements": disagreements_orig,
        "unseen_stochastic_seeds_s202_s303_96": {
            "sample_size": len(rows_96_supp),
            "decode_configs": list(SUPP_DECODE_TAGS),
            "two_auditor_iaa_96": iaa_96_supp,
            "factual_verifier_arena": ver_fact_supp,
            "strict_verifier_arena": ver_strict_supp,
            "paired_verifier_tests": build_paired_tests(rows_96_supp),
            "disagreements": disagreements_supp,
            "union_tiebreak_sensitivity_V4_arth": eval_union_tiebreak(rows_96_supp, lambda r: r["V4_arth_gate"]),
        },
        "complete_all_seeds_192": {
            "sample_size": len(rows_192_all),
            "decode_configs": list(ALL_DECODE_TAGS),
            "two_auditor_iaa_192": iaa_192_all,
            "factual_verifier_arena": ver_fact_192,
            "strict_verifier_arena": ver_strict_192,
            "paired_verifier_tests": build_paired_tests(rows_192_all),
            "optional_10query_qualifier_sensitivity_192": ver_fact_192,
            "legacy_strict_10query_required_sensitivity_192": legacy_10q_sensitivity_192,
            "union_tiebreak_sensitivity_V4_arth": eval_union_tiebreak(rows_192_all, lambda r: r["V4_arth_gate"]),
            "disagreements": disagreements_192,
        },
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    (GOLD_V5_DIR / "study2c_gold_192_v5.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    s2c_reader_payload = {
        "benchmark_id": "study2c_192_reconciled_gold_v5",
        "provenance": "author_supervised_dual_llm_adjudicated_gold",
        "ai_assisted": True,
        "verifier_in_tiebreak": False,
        "strictly_nonself_judges": True,
        "two_auditor_iaa_96": iaa_96_orig,
        "two_auditor_iaa_192": iaa_192_all,
        "disagreements_192": disagreements_192,
        "rows": rows_192_all,
    }
    (GOLD_V5_DIR / "study2c_192_reconciled_gold_v5.json").write_text(
        json.dumps(s2c_reader_payload, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=EVIDENCE / "study2c-96-noncircular-gold-v4.json")
    args = parser.parse_args()
    res = recompute_96_study2c_gold(args.out)
    print(json.dumps({
        "provenance": res["provenance"],
        "iaa_96_orig": res["two_auditor_iaa_96"]["overall_passage_kappa"],
        "iaa_192_all": res["complete_all_seeds_192"]["two_auditor_iaa_192"]["overall_passage_kappa"],
        "n96_v4_arth": res["noncircular_factual_verifier_arena"]["V4_arth_gate"],
        "n192_v4_arth": res["complete_all_seeds_192"]["factual_verifier_arena"]["V4_arth_gate"],
        "n192_mc050": res["complete_all_seeds_192"]["factual_verifier_arena"]["MiniCheck_DeBERTa_Linearized_050"],
        "n192_llmv_cal": res["complete_all_seeds_192"]["factual_verifier_arena"]["ZeroShot_CrossFamily_LLM_Verifier_CalMatch"],
    }, indent=2))


if __name__ == "__main__":
    main()
