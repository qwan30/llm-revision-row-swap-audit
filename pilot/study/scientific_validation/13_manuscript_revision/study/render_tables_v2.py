from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
TABLES_V2 = HERE / "tables_v2"
RUNGS = ("L1_preserve", "L2_lookup_8row", "L3_correct_16row")
RUNG_SHORT = {
    "L1_preserve": "Rung 1 (L1: 3-row preserve)",
    "L2_lookup_8row": "Rung 2 (L2: 8-row lookup)",
    "L3_correct_16row": "Rung 3 (L3: 16-row correct)",
}
FAMILY_SHORT = {
    "qwen2.5-7b": "Qwen2.5-7B-Instruct (Alibaba)",
    "llama3.1-8b": "Llama-3.1-8B-Instruct (Meta)",
    "mistral-7b": "Mistral-7B-Instruct-v0.3 (Mistral AI)",
    "phi4-mini": "Phi-4-Mini-Instruct (Microsoft)",
}
VERIFIER_LABELS = {
    "V1_numeric": "V1: Numeric match anywhere",
    "V2_fields_only": "V2: Number + 5 fields (unanchored)",
    "V3_panel_anchor_only": "V3: Panel-only anchor",
    "V4_full_scope_passage_gate": "V4: Full-scope + passage gate (ours)",
    "V5_calibrated_logistic": "V5: Calibrated L2 logistic (claim-only)",
    "V5_plus_passage_gate": "V5 + Passage Gate (symmetric ablation)",
}
REDTEAM_LABELS = {
    "A01_clean_positive_short": "A01: Clean positive (short)",
    "A02_clean_positive_verbose_45w": "A02: Clean positive (45w verbose)",
    "A03_wrong_number_near_decoy": "A03: Wrong number (near decoy)",
    "A04_wrong_number_far_decoy": "A04: Wrong number (far decoy)",
    "A05_wrong_panel_decoy": "A05: Wrong panel (decoy code)",
    "A06_wrong_dataset": "A06: Wrong dataset",
    "A07_wrong_split": "A07: Wrong split",
    "A08_wrong_metric": "A08: Wrong metric",
    "A09_triple_metadata_corruption": "A09: Triple metadata corruption",
    "A10_whole_row_decoy_copy": "A10: Whole-row decoy copy",
    "A11_method_swap_within_target": "A11: Method swap within target",
    "A12_coarse_2decimal_rounding_collision": "A12: Coarse 2-decimal rounding",
    "A13_target_panel_dev_copy": "A13: Same-panel dev-split copy",
    "A14_target_panel_tfidf_copy": "A14: Same-panel TF--IDF copy",
    "A15_directional_inversion_passage": "A15: Directional inversion (passage)",
    "A16_exact_4decimal_positive": "A16: Exact 4-decimal positive",
}


def write_tex_table(path: Path, columns: str, header: list[str], rows: list[list[str] | str]) -> None:
    lines = [fr"\begin{{tabular}}{{{columns}}}", r"\toprule", " & ".join(header) + r"\\", r"\midrule"]
    for row in rows:
        if isinstance(row, str):
            lines.append(row)
        else:
            lines.append(" & ".join(map(str, row)) + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def wilson_ci_pct(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    return max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


def fmt_num(val: float, decimals: int = 2, signed: bool = True) -> str:
    v = 0.0 if abs(val) < 1e-9 else val
    s = f"{v:+.{decimals}f}" if signed else f"{v:.{decimals}f}"
    return f"${s}$"


def fmt_ci(lo: float, hi: float, decimals: int = 2) -> str:
    l_v = 0.0 if abs(lo) < 1e-9 else lo
    h_v = 0.0 if abs(hi) < 1e-9 else hi
    return f"$[{l_v:+.{decimals}f},\\; {h_v:+.{decimals}f}]$"


def fmt_p(p: float) -> str:
    if p <= 0.0:
        return "$<10^{-16}$"
    if p >= 0.01:
        return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"
    if p >= 0.001:
        return f"{p:.4f}"
    exp = int(math.floor(math.log10(p)))
    mant = p / (10.0 ** exp)
    return fr"${mant:.2f}\times 10^{{{exp}}}$"


def render(out_dir: Path, tables_dir: Path = TABLES_V2) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cases_manifest = json.loads((EVIDENCE / "cases_v2.json").read_text(encoding="utf-8"))
    datasets = cases_manifest["datasets"]

    ret_rows: list[list[str] | str] = []
    tot_docs, tot_q, tot_dev, tot_qrels, tot_mask = 0, 0, 0, 0, 0
    beir_vals, bm25_vals, rm3_vals, tfidf_vals = [], [], [], []
    for s in datasets:
        docs = int(s["corpus_docs"])
        tq = int(s["test_queries"])
        dq = int(s.get("dev_queries_scored", 0))
        qr = int(s["qrels"])
        mask = int(s["self_matches"]) + int(s["exact_text_clones_masked"])
        beir_b = float(s["beir_table2_bm25"])
        b_val = float(s["full_test_means"]["BM25"])
        r_val = float(s["full_test_means"]["BM25 + RM3"])
        t_val = float(s["full_test_means"]["BM25 + TF-IDF"])
        tot_docs += docs
        tot_q += tq
        tot_dev += dq
        tot_qrels += qr
        tot_mask += mask
        beir_vals.append(beir_b)
        bm25_vals.append(b_val)
        rm3_vals.append(r_val)
        tfidf_vals.append(t_val)
        dev_str = f"{dq:,}" if dq > 0 else "sim."
        ret_rows.append([
            s["dataset"],
            f"{docs:,}",
            f"{tq:,}",
            dev_str,
            f"{qr:,}",
            f"{mask:,}",
            f"{beir_b:.3f}",
            f"{b_val:.3f}",
            f"{r_val:.3f}",
            f"{t_val:.3f}",
        ])
    ret_rows.append(r"\midrule")
    ret_rows.append([
        "Total / Macro",
        f"{tot_docs:,}",
        f"{tot_q:,}",
        f"{tot_dev:,}",
        f"{tot_qrels:,}",
        f"{tot_mask:,}",
        f"{sum(beir_vals)/len(beir_vals):.3f}",
        f"{sum(bm25_vals)/len(bm25_vals):.3f}",
        f"{sum(rm3_vals)/len(rm3_vals):.3f}",
        f"{sum(tfidf_vals)/len(tfidf_vals):.3f}",
    ])
    write_tex_table(
        out_dir / "retrieval-table.tex",
        "lrrrrrrrrr",
        ["Dataset", "Docs", "Test Q", "Dev Q", "Qrels", "Masked", "BEIR T2", "BM25", "+ RM3", "+ TF--IDF"],
        ret_rows,
    )

    held = json.loads((tables_dir / "sealed_heldout-summary-v2.json").read_text(encoding="utf-8"))
    cells_by_key = {(r["rung"], r["condition"]): r for r in held["cells"]}

    held_rows: list[list[str] | str] = []
    tot_clm = tot_cor = tot_mis = tot_non = tot_tid = tot_oid = tot_bd_clm = 0
    for r_idx, rung in enumerate(RUNGS):
        for cond in ("A", "B", "C", "D"):
            c_obj = cells_by_key[(rung, cond)]
            clm = int(c_obj["claims"])
            cor = int(c_obj["correct"])
            mis = int(c_obj["misattributed"])
            non_res = int(c_obj["other_error"]) + int(c_obj["ambiguous"]) + int(c_obj["omitted"])
            pct = float(c_obj["misattribution_pct"])
            err_pct = float(c_obj["any_error_pct"])
            lo, hi = wilson_ci_pct(mis, clm)
            tid = int(c_obj["target_id"])
            oid = int(c_obj["other_row_id"])
            tot_clm += clm
            tot_cor += cor
            tot_mis += mis
            tot_non += non_res
            tot_tid += tid
            tot_oid += oid
            if cond in ("B", "D"):
                tot_bd_clm += clm
            r_label = RUNG_SHORT[rung] if cond == "A" else ""
            tid_str = f"{tid}/{clm}" if cond in ("B", "D") else "--"
            oid_str = str(oid) if cond in ("B", "D") else "--"
            held_rows.append([
                r_label,
                cond,
                f"{cor}/{clm}",
                f"{mis} ({pct:.2f}\\%)",
                f"[{lo:.2f}, {hi:.2f}]",
                f"{err_pct:.2f}\\%",
                str(non_res),
                tid_str,
                oid_str,
            ])
        if r_idx < len(RUNGS) - 1:
            held_rows.append(r"\midrule")

    held_rows.append(r"\midrule")
    tot_lo, tot_hi = wilson_ci_pct(tot_mis, tot_clm)
    tot_pct = float(held["overall_misattribution_pct"])
    tot_err_pct = float(held["overall_any_error_pct"])
    held_rows.append([
        "All Held-Out Rungs",
        "A--D",
        f"{tot_cor:,}/{tot_clm:,}",
        f"{tot_mis} ({tot_pct:.2f}\\%)",
        f"[{tot_lo:.2f}, {tot_hi:.2f}]",
        f"{tot_err_pct:.2f}\\%",
        f"{tot_non:,}",
        f"{tot_tid:,}/{tot_bd_clm:,}",
        str(tot_oid),
    ])
    write_tex_table(
        out_dir / "heldout-table.tex",
        "llrrrrrrr",
        ["Difficulty Rung", "Cell", "Correct", "Misattrib. (\\%)", "95\\% Wilson CI", "Any Err.", "Non-Mis.", "Target IDs", "Wrong IDs"],
        held_rows,
    )

    fam_by_key = {(r["rung"], r["model_family"]): r for r in held["families"]}
    fc_rows: list[list[str] | str] = []
    for f_key in FAMILY_SHORT:
        r1 = fam_by_key[("L1_preserve", f_key)]
        r2 = fam_by_key[("L2_lookup_8row", f_key)]
        r3 = fam_by_key[("L3_correct_16row", f_key)]
        f_mis = int(r1["misattributed"]) + int(r2["misattributed"]) + int(r3["misattributed"])
        f_cor = int(r1["correct"]) + int(r2["correct"]) + int(r3["correct"])
        f_clm = int(r1["claims"]) + int(r2["claims"]) + int(r3["claims"])
        f_pct = (f_mis / f_clm) * 100.0
        f_err = ((f_clm - f_cor) / f_clm) * 100.0
        flo, fhi = wilson_ci_pct(f_mis, f_clm)
        fc_rows.append([
            FAMILY_SHORT[f_key],
            f"{r1['misattributed']}/{r1['claims']} ({r1['misattribution_pct']:.2f}\\%)",
            f"{r2['misattributed']}/{r2['claims']} ({r2['misattribution_pct']:.2f}\\%)",
            f"{r3['misattributed']}/{r3['claims']} ({r3['misattribution_pct']:.2f}\\%)",
            f"{f_mis}/{f_clm} ({f_pct:.2f}\\%)",
            f"[{flo:.2f}, {fhi:.2f}]",
            f"{f_err:.2f}\\%",
        ])
    fc_rows.append(r"\midrule")
    rung_tot = {}
    for r in RUNGS:
        rm = sum(int(fam_by_key[(r, f)]["misattributed"]) for f in FAMILY_SHORT)
        rn = sum(int(fam_by_key[(r, f)]["claims"]) for f in FAMILY_SHORT)
        rung_tot[r] = (rm, rn, rm / rn * 100.0)
    fc_rows.append([
        "All 4 Model Families",
        f"{rung_tot['L1_preserve'][0]}/{rung_tot['L1_preserve'][1]:,} ({rung_tot['L1_preserve'][2]:.2f}\\%)",
        f"{rung_tot['L2_lookup_8row'][0]}/{rung_tot['L2_lookup_8row'][1]:,} ({rung_tot['L2_lookup_8row'][2]:.2f}\\%)",
        f"{rung_tot['L3_correct_16row'][0]}/{rung_tot['L3_correct_16row'][1]:,} ({rung_tot['L3_correct_16row'][2]:.2f}\\%)",
        f"{tot_mis}/{tot_clm:,} ({tot_pct:.2f}\\%)",
        f"[{tot_lo:.2f}, {tot_hi:.2f}]",
        f"{tot_err_pct:.2f}\\%",
    ])
    write_tex_table(
        out_dir / "family-table.tex",
        "lrrrrrr",
        ["Model Family", "Rung 1 (L1)", "Rung 2 (L2)", "Rung 3 (L3)", "Overall Misattrib.", "95\\% Wilson CI", "Any Err."],
        fc_rows,
    )

    contrast_rows: list[list[str] | str] = []
    strata = [
        ("Overall (L1--L3)", held["overall_contrasts"]),
        ("Rung 1 (L1: 3-row)", held["rung_contrasts"]["L1_preserve"]),
        ("Rung 2 (L2: 8-row)", held["rung_contrasts"]["L2_lookup_8row"]),
        ("Rung 3 (L3: 16-row)", held["rung_contrasts"]["L3_correct_16row"]),
    ]
    for s_idx, (s_label, c_list) in enumerate(strata):
        for c_idx, c_obj in enumerate(c_list):
            b_lo, b_hi = c_obj["bootstrap95_pp"]
            t_lo, t_hi = c_obj["cluster_t95_pp"]
            contrast_rows.append([
                s_label if c_idx == 0 else "",
                f"${c_obj['contrast']}$",
                f"{fmt_num(float(c_obj['estimate_pp']))} pp",
                fmt_ci(float(b_lo), float(b_hi)),
                fmt_ci(float(t_lo), float(t_hi)),
                f"{c_obj['design_effect']:.2f}",
                fmt_p(float(c_obj["wilcoxon_p"])),
                fmt_p(float(c_obj["permutation_p"])),
                fmt_p(float(c_obj["holm_perm_p"])),
                fmt_p(float(c_obj["bh_fdr_perm_q"])),
            ])
        if s_idx < len(strata) - 1:
            contrast_rows.append(r"\midrule")

    write_tex_table(
        out_dir / "contrasts-table.tex",
        "llrrrrrrrr",
        [
            "Stratum ($B=36$)",
            "Contrast",
            "Est.",
            "10k Boot 95\\% CI",
            "Cluster $t_{35}$ CI",
            "DEFF",
            "Wilc.\\ $p$",
            "Perm.\\ $p$",
            "Holm $p$",
            "BH $q$",
        ],
        contrast_rows,
    )

    glm_eff = held["glm_active_rungs_effect"]
    glm_rxf = held["glm_active_rung_x_family"]
    param_labels = {
        "intercept": "Intercept",
        "near_proximity": "Near proximity ($\\pm 0.5$ marginal)",
        "id_citation": "ID citation ($\\pm 0.5$ marginal)",
        "near_x_id_interaction": "Near $\\times$ ID interaction",
        "rung_L3_vs_L2": "Rung L3 vs.\\ L2",
        "family_llama3.1-8b_vs_qwen2.5-7b": "Llama-3.1-8B vs.\\ Qwen2.5-7B",
        "family_mistral-7b_vs_qwen2.5-7b": "Mistral-7B vs.\\ Qwen2.5-7B",
        "family_phi4-mini_vs_qwen2.5-7b": "Phi-4-Mini vs.\\ Qwen2.5-7B",
    }
    glm_rows: list[list[str] | str] = []
    for c in glm_eff["coefficients"]:
        if c["parameter"] == "intercept":
            continue
        glm_rows.append([
            param_labels.get(c["parameter"], c["parameter"].replace("_", r"\_")),
            fmt_num(float(c["beta"]), 3),
            f"{c['robust_se']:.3f}",
            f"{c['odds_ratio']:.2f}",
            f"[{c['or_ci95_low']:.2f}, {c['or_ci95_high']:.2f}]",
            fmt_num(float(c["t_stat"]), 2),
            fmt_p(float(c["p_value"])),
        ])
    wald = glm_rxf["wald_rung_x_family"]
    glm_rows.append(r"\midrule")
    glm_rows.append([
        f"Joint Wald test: Rung $\\times$ Family ($F_{{{wald['df1']},{wald['df2']}}}$)",
        "--",
        "--",
        "--",
        "--",
        f"{wald['wald_f']:.2f}",
        fmt_p(float(wald["p_value_f"])),
    ])
    write_tex_table(
        out_dir / "glm-table.tex",
        "lrrrrrr",
        ["Effect-Coded Term (Active L2+L3, $N=2{,}304$)", "$\\hat{\\beta}$", "Cluster SE", "OR", "95\\% $t_{35}$ OR CI", "$t_{35} / F$", "$p$"],
        glm_rows,
    )

    ver_eval = json.loads((tables_dir / "verifier-heldout-v2.json").read_text(encoding="utf-8"))
    v_fit = json.loads((EVIDENCE / "verifier_fit_v2.json").read_text(encoding="utf-8"))
    rt_e2e = ver_eval["redteam_16_vector_e2e_prose"]["vectors"]
    pos_keys = ("A01_clean_positive_short", "A02_clean_positive_verbose_45w", "A16_exact_4decimal_positive")
    neg_core = (
        "A03_wrong_number_near_decoy", "A04_wrong_number_far_decoy", "A05_wrong_panel_decoy",
        "A06_wrong_dataset", "A07_wrong_split", "A08_wrong_metric",
        "A09_triple_metadata_corruption", "A10_whole_row_decoy_copy",
        "A11_method_swap_within_target", "A12_coarse_2decimal_rounding_collision",
    )
    neg_scope = ("A13_target_panel_dev_copy", "A14_target_panel_tfidf_copy")

    ver_rows: list[list[str] | str] = []
    for v_key, v_label in VERIFIER_LABELS.items():
        ep = ver_eval["summary_end_to_end_passages"][v_key]
        jp = ver_eval["summary_pure_judge_passages"][v_key]
        jc = ver_eval["summary_judge_audited_claims"][v_key]

        pos_rej = sum(rt_e2e[k]["verifiers"][v_key]["evaluated"] - rt_e2e[k]["verifiers"][v_key]["accepted"] for k in pos_keys)
        pos_tot = sum(rt_e2e[k]["verifiers"][v_key]["evaluated"] for k in pos_keys)
        core_fa = sum(rt_e2e[k]["verifiers"][v_key]["accepted"] for k in neg_core)
        core_tot = sum(rt_e2e[k]["verifiers"][v_key]["evaluated"] for k in neg_core)
        sc_fa = sum(rt_e2e[k]["verifiers"][v_key]["accepted"] for k in neg_scope)
        sc_tot = sum(rt_e2e[k]["verifiers"][v_key]["evaluated"] for k in neg_scope)
        inv_fa = rt_e2e["A15_directional_inversion_passage"]["verifiers"][v_key]["accepted"]
        inv_tot = rt_e2e["A15_directional_inversion_passage"]["verifiers"][v_key]["evaluated"]

        ver_rows.append([
            v_label,
            f"{ep['false_rejected']:,}/{ep['true_available']:,} | {ep['wrong_accepted']:,}/{ep['wrong_available']:,}",
            f"{jp['false_rejected']:,}/{jp['true_available']:,} | {jp['wrong_accepted']:,}/{jp['wrong_available']:,}",
            f"{jc['false_rejected']:,}/{jc['true_available']:,} | {jc['wrong_accepted']:,}/{jc['wrong_available']:,}",
            f"{pos_rej}/{pos_tot}",
            f"{core_fa}/{core_tot}",
            f"{sc_fa}/{sc_tot}",
            f"{inv_fa}/{inv_tot}",
        ])

    write_tex_table(
        out_dir / "verifier-table.tex",
        "lrrrrrrr",
        [
            "Verifier",
            r"\shortstack[r]{Det.\ Pass.\\(FR $|$ FA)}",
            r"\shortstack[r]{Pure Judge Pass.\\(FR $|$ FA)}",
            r"\shortstack[r]{Pure Judge Claims\\(FR $|$ FA)}",
            r"\shortstack[r]{Prose\\Pos FR}",
            r"\shortstack[r]{A03--12\\FA}",
            r"\shortstack[r]{A13--14\\FA}",
            r"\shortstack[r]{A15\\FA}",
        ],
        ver_rows,
    )

    rt_rows: list[list[str] | str] = []
    for vec_key, vec_label in REDTEAM_LABELS.items():
        vobj = rt_e2e[vec_key]
        role = "POS" if vobj["is_positive_vector"] else "NEG"
        row_cells = [vec_label, role, str(vobj["evaluated_units"])]
        for v_key in VERIFIER_LABELS:
            m = vobj["verifiers"][v_key]
            row_cells.append(f"{m['accepted']}/{m['evaluated']} ({m['acceptance_rate']*100:.0f}\\%)")
        rt_rows.append(row_cells)
    write_tex_table(
        out_dir / "redteam-detail-table.tex",
        "llrrrrrrr",
        ["L3 E2E Prose Vector (Sealed $B=36$)", "Role", "N", "V1", "V2", "V3", "V4 (Ours)", "V5", "V5+Gate"],
        rt_rows,
    )

    def build_sec_rows(blocks: list[tuple[str, list[dict]]]) -> list[list[str] | str]:
        rows_out: list[list[str] | str] = []
        for s_idx, (s_lbl, clist) in enumerate(blocks):
            for c_idx, co in enumerate(clist):
                t_lo, t_hi = co["cluster_t95_pp"]
                rows_out.append([
                    s_lbl if c_idx == 0 else "",
                    f"${co['contrast']}$",
                    f"{fmt_num(float(co['estimate_pp']))} pp",
                    fmt_ci(float(t_lo), float(t_hi)),
                    fmt_p(float(co["wilcoxon_p"])),
                    fmt_p(float(co["permutation_p"])),
                    fmt_p(float(co["holm_perm_p"])),
                    fmt_p(float(co["bh_fdr_perm_q"])),
                ])
            if s_idx < len(blocks) - 1:
                rows_out.append(r"\midrule")
        return rows_out

    sec_any_blocks = [
        ("Parser any\\_error (Overall)", held["secondary_any_error_contrasts"]["overall"]),
        ("Parser any\\_error (L1)", held["secondary_any_error_contrasts"]["by_rung"]["L1_preserve"]),
        ("Parser any\\_error (L2)", held["secondary_any_error_contrasts"]["by_rung"]["L2_lookup_8row"]),
        ("Parser any\\_error (L3)", held["secondary_any_error_contrasts"]["by_rung"]["L3_correct_16row"]),
        ("Pure Judge any\\_error (Overall)", held["judge_only_any_error_contrast_sensitivity"]["overall_contrasts"]),
        ("Pure Judge any\\_error (L1)", held["judge_only_any_error_contrast_sensitivity"]["rung_contrasts"]["L1_preserve"]),
        ("Pure Judge any\\_error (L2)", held["judge_only_any_error_contrast_sensitivity"]["rung_contrasts"]["L2_lookup_8row"]),
        ("Pure Judge any\\_error (L3)", held["judge_only_any_error_contrast_sensitivity"]["rung_contrasts"]["L3_correct_16row"]),
    ]
    write_tex_table(
        out_dir / "secondary-contrasts-table.tex",
        "llrrrrrr",
        ["Endpoint / Stratum ($B=36$)", "Contrast", "Est.", "Cluster $t_{35}$ CI", "Wilc.\\ $p$", "Perm.\\ $p$", "Holm $p$", "BH $q$"],
        build_sec_rows(sec_any_blocks),
    )

    sec_jmis_blocks = [
        ("Pure Judge misattrib.\\ (Overall)", held["judge_only_contrast_sensitivity"]["overall_contrasts"]),
        ("Pure Judge misattrib.\\ (L1)", held["judge_only_contrast_sensitivity"]["rung_contrasts"]["L1_preserve"]),
        ("Pure Judge misattrib.\\ (L2)", held["judge_only_contrast_sensitivity"]["rung_contrasts"]["L2_lookup_8row"]),
        ("Pure Judge misattrib.\\ (L3)", held["judge_only_contrast_sensitivity"]["rung_contrasts"]["L3_correct_16row"]),
    ]
    write_tex_table(
        out_dir / "secondary-judge-table.tex",
        "llrrrrrr",
        ["Endpoint / Stratum ($B=36$)", "Contrast", "Est.", "Cluster $t_{35}$ CI", "Wilc.\\ $p$", "Perm.\\ $p$", "Holm $p$", "BH $q$"],
        build_sec_rows(sec_jmis_blocks),
    )

    cs_rows: list[list[str] | str] = []
    for sp_key, sp_lbl in (
        ("train_dev", "train\\_dev ($B=36$)"),
        ("calibration_val", "calibration\\_val ($B=24$)"),
        ("sealed_heldout", "sealed\\_heldout ($B=36$)"),
    ):
        sd = json.loads((tables_dir / f"{sp_key}-summary-v2.json").read_text(encoding="utf-8"))
        rc = {}
        for c in sd["cells"]:
            r = c["rung"]
            rc.setdefault(r, [0, 0])
            rc[r][0] += int(c["misattributed"])
            rc[r][1] += int(c["claims"])
        ov_m = {x["contrast"]: (0.0 if abs(float(x["estimate_pp"])) < 1e-9 else float(x["estimate_pp"])) for x in sd["overall_contrasts"]}
        ov_e = {x["contrast"]: (0.0 if abs(float(x["estimate_pp"])) < 1e-9 else float(x["estimate_pp"])) for x in sd["secondary_any_error_contrasts"]["overall"]}
        cs_rows.append([
            sp_lbl,
            f"{rc['L1_preserve'][0]/rc['L1_preserve'][1]*100:.2f}\\%",
            f"{rc['L2_lookup_8row'][0]/rc['L2_lookup_8row'][1]*100:.2f}\\%",
            f"{rc['L3_correct_16row'][0]/rc['L3_correct_16row'][1]*100:.2f}\\%",
            f"{fmt_num(ov_m['C - A'])} pp",
            f"{fmt_num(ov_m['D - C'])} pp",
            f"{fmt_num(ov_e['D - C'])} pp",
            f"{fmt_num(ov_e['B - A'])} pp",
        ])
    write_tex_table(
        out_dir / "cross-split-table.tex",
        "lrrrrrrr",
        ["Split", "L1 Mis.", "L2 Mis.", "L3 Mis.", "Mis. $C-A$", "Mis. $D-C$", "AnyErr $D-C$", "AnyErr $B-A$"],
        cs_rows,
    )

    best_c = float(v_fit["models"]["V5_calibrated_logistic"]["best_C"])
    best_c_str = f"{best_c:g}"
    sds = v_fit["training_matrix_stats"]["feature_sds"]
    coefs = v_fit["models"]["V5_calibrated_logistic"]["coefficients"]
    feats = v_fit["features"]
    cv_grid = v_fit["models"]["V5_calibrated_logistic"].get("cv_grid", [])
    best_cv = next((g for g in cv_grid if float(g["C"]) == best_c), None)
    cv_margin = float(best_cv["mean_margin"]) if best_cv else 0.0
    feat_desc = {
        "dataset_agreement": "Exact dataset match between claim and candidate row",
        "split_agreement": "Exact split match (test vs.\\ dev)",
        "panel_agreement": "Claim panel matches candidate row panel",
        "method_agreement": "Claim method matches candidate row method",
        "metric_agreement": "Exact metric match (nDCG@10 vs.\\ MRR@10)",
        "target_scope_anchor": "Candidate row matches full authoritative target scope (dataset, test, panel, metric, allowed method)",
        "row_token_coverage": "Symmetric row-token recall in claim (length-invariant)",
        "scaled_absolute_distance": "Scaled numeric gap $\\min(1, |v_{\\text{claim}} - v_{\\text{row}}| / 0.1)$",
        "number_agreement": "Exact decimal equality between normalized claim and row score ($v_{\\text{claim}} = v_{\\text{row}}$)",
        "precision_agreement": "Claim decimal places $p_{\\text{claim}} \\ge p_{\\text{row}}$ (at least 3 decimals)",
    }
    coef_rows: list[list[str] | str] = []
    for fname, w_val in zip(feats, coefs):
        sd_val = float(sds[fname])
        fname_tex = fname.replace("_", r"\_")
        coef_rows.append([
            fr"\texttt{{{fname_tex}}}",
            feat_desc[fname],
            f"{sd_val:.4f}",
            fmt_num(float(w_val), 4),
        ])
    coef_rows.append(r"\midrule")
    intercept = float(v_fit["models"]["V5_calibrated_logistic"]["intercept"])
    thresh = float(v_fit["models"]["V5_calibrated_logistic"]["threshold"])
    coef_rows.append([
        r"Intercept $\beta_0$ / Cutoff $\tau^*$",
        f"Rank 10/10, L2 $C={best_c_str}$, 6-fold CV margin ${cv_margin:.4f}$, cutoff $\\tau^* = {thresh:.4f}$",
        "--",
        fmt_num(intercept, 4),
    ])
    write_tex_table(
        out_dir / "coefficients-table.tex",
        "llrr",
        ["Feature", "Operational Definition", "Train SD", "V5 Weight ($\\beta_j$)"],
        coef_rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "paper/generated")
    parser.add_argument("--tables", type=Path, default=TABLES_V2)
    args = parser.parse_args()
    render(args.out, args.tables)
