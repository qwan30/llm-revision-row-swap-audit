from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
RUNGS = ("L1_preserve", "L2_lookup_8row", "L3_correct_16row")
RUNG_SHORT = {
    "L1_preserve": "Rung 1 (L1: 3-row preserve)",
    "L2_lookup_8row": "Rung 2 (L2: 8-row lookup)",
    "L3_correct_16row": "Rung 3 (L3: 16-row correct)",
}
FAMILY_SHORT = {
    "qwen2.5-3b": "Qwen2.5-3B-Instruct (Alibaba)",
    "llama3.2-3b": "Llama-3.2-3B-Instruct (Meta)",
    "gemma2-2b": "Gemma-2-2B-IT (Google)",
    "phi4-mini": "Phi-4-Mini-Instruct (Microsoft)",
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


def wilcoxon_p(diffs: list[float]) -> float:
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n < 5:
        return 1.0
    abs_vals = sorted((abs(d), d > 0) for d in nz)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j < n and abs(abs_vals[j][0] - abs_vals[i][0]) < 1e-12:
            j += 1
        avg_r = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[k] = avg_r
        i = j
    w_pos = sum(r for r, (_, pos) in zip(ranks, abs_vals) if pos)
    w_neg = sum(r for r, (_, pos) in zip(ranks, abs_vals) if not pos)
    w = min(w_pos, w_neg)
    mean_w = n * (n + 1) / 4.0
    tie_corr = 0.0
    i = 0
    while i < n:
        j = i
        while j < n and abs(abs_vals[j][0] - abs_vals[i][0]) < 1e-12:
            j += 1
        t = j - i
        if t > 1:
            tie_corr += t * t * t - t
        i = j
    var_w = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_corr) / 24.0
    if var_w <= 0:
        return 1.0
    z = (abs(w - mean_w) - 0.5) / math.sqrt(var_w)
    return min(1.0, math.erfc(z / math.sqrt(2.0)))


def newcombe_paired_ci_pp(pairs: list[tuple[int, int]]) -> tuple[float, float]:
    n = len(pairs)
    if n == 0:
        return 0.0, 0.0
    a = sum(1 for x, y in pairs if x == 1 and y == 1)
    b = sum(1 for x, y in pairs if x == 1 and y == 0)
    c = sum(1 for x, y in pairs if x == 0 and y == 1)
    d = sum(1 for x, y in pairs if x == 0 and y == 0)
    p1 = (a + b) / n
    p2 = (a + c) / n
    diff = p1 - p2
    z = 1.959963984540054

    def wilson(p: float) -> tuple[float, float]:
        denom = 1.0 + z * z / n
        center = (p + z * z / (2.0 * n)) / denom
        half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
        return max(0.0, center - half), min(1.0, center + half)

    l1, u1 = wilson(p1)
    l2, u2 = wilson(p2)
    phi = 0.0
    denom_phi = (a + b) * (c + d) * (a + c) * (b + d)
    if denom_phi > 0:
        num = a * d - b * c
        corr = max(0.0, abs(num) - n / 2.0)
        phi = (corr if num >= 0 else -corr) / math.sqrt(denom_phi)
    dl = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2.0 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    du = math.sqrt(max(0.0, (u1 - p1) ** 2 - 2.0 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return (diff - dl) * 100.0, (diff + du) * 100.0


def fmt_p(p: float) -> str:
    if p >= 0.01:
        return f"{p:.2f}"
    exp = int(math.floor(math.log10(p)))
    mant = p / (10.0 ** exp)
    return fr"${mant:.2f}\times 10^{{{exp}}}$"


def render(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cases_manifest = json.loads((EVIDENCE / "cases_v2.json").read_text(encoding="utf-8"))
    datasets = cases_manifest["datasets"]

    ret_rows: list[list[str] | str] = []
    tot_docs, tot_q, tot_qrels, tot_mask = 0, 0, 0, 0
    bm25_vals, rm3_vals, tfidf_vals = [], [], []
    for s in datasets:
        docs = int(s["corpus_docs"])
        tq = int(s["test_queries"])
        qr = int(s["qrels"])
        mask = int(s["self_matches"]) + int(s["exact_text_clones_masked"])
        b_val = float(s["full_test_means"]["BM25"])
        r_val = float(s["full_test_means"]["BM25 + RM3"])
        t_val = float(s["full_test_means"]["BM25 + TF-IDF"])
        tot_docs += docs
        tot_q += tq
        tot_qrels += qr
        tot_mask += mask
        bm25_vals.append(b_val)
        rm3_vals.append(r_val)
        tfidf_vals.append(t_val)
        grades_str = ", ".join(map(str, s["grades"]))
        ret_rows.append([
            s["dataset"],
            f"{docs:,}",
            f"{tq:,}",
            f"{qr:,}",
            grades_str,
            f"{mask:,}",
            f"{b_val:.3f}",
            f"{r_val:.3f}",
            f"{t_val:.3f}",
        ])
    ret_rows.append(r"\midrule")
    ret_rows.append([
        "Total / Macro Mean",
        f"{tot_docs:,}",
        f"{tot_q:,}",
        f"{tot_qrels:,}",
        "1, 2",
        f"{tot_mask:,}",
        f"{sum(bm25_vals)/len(bm25_vals):.3f}",
        f"{sum(rm3_vals)/len(rm3_vals):.3f}",
        f"{sum(tfidf_vals)/len(tfidf_vals):.3f}",
    ])
    write_tex_table(
        out_dir / "retrieval-table.tex",
        "lrrrrrrrr",
        ["Dataset", "Docs", "Queries", "Qrels", "Grades", "Masked", "BM25", "+ RM3", "+ TF--IDF"],
        ret_rows,
    )

    held_summary = json.loads((EVIDENCE / "runs_v2/sealed_heldout/summary.json").read_text(encoding="utf-8"))
    held_runs = json.loads((EVIDENCE / "runs_v2/sealed_heldout/runs.json").read_text(encoding="utf-8"))["runs"]

    held_rows: list[list[str] | str] = []
    tot_rev, tot_clm, tot_cor, tot_mis, tot_non, tot_tid, tot_oid = 0, 0, 0, 0, 0, 0, 0
    for r_idx, rung in enumerate(RUNGS):
        r_obj = held_summary["rungs"][rung]
        for cond in ("A", "B", "C", "D"):
            c_obj = r_obj["by_condition"][cond]
            rev = int(c_obj["revisions"])
            clm = int(c_obj["claims"])
            cor = int(c_obj["correct"])
            mis = int(c_obj["misattributed"])
            non_res = int(c_obj.get("other_error", 0)) + int(c_obj.get("ambiguous", 0)) + int(c_obj.get("omitted", 0))
            pct = float(c_obj["misattribution_pct"])
            lo, hi = wilson_ci_pct(mis, clm)
            tid = int(c_obj["target_id"])
            oid = int(c_obj["other_row_id"])
            tot_rev += rev
            tot_clm += clm
            tot_cor += cor
            tot_mis += mis
            tot_non += non_res
            tot_tid += tid
            tot_oid += oid
            r_label = RUNG_SHORT[rung] if cond == "A" else ""
            tid_str = f"{tid}/{clm}" if cond in ("B", "D") else f"0/{clm}"
            oid_str = str(oid) if cond in ("B", "D") else "0"
            held_rows.append([
                r_label,
                cond,
                f"{cor}/{clm}",
                f"{mis} ({pct:.2f}\\%)",
                f"[{lo:.2f}, {hi:.2f}]",
                str(non_res),
                tid_str,
                oid_str,
            ])
        if r_idx < len(RUNGS) - 1:
            held_rows.append(r"\midrule")

    held_rows.append(r"\midrule")
    tot_lo, tot_hi = wilson_ci_pct(tot_mis, tot_clm)
    tot_pct = (tot_mis / tot_clm) * 100.0
    held_rows.append([
        "All Held-Out Rungs",
        "A--D",
        f"{tot_cor:,}/{tot_clm:,}",
        f"{tot_mis} ({tot_pct:.2f}\\%)",
        f"[{tot_lo:.2f}, {tot_hi:.2f}]",
        f"{tot_non:,}",
        f"{tot_tid:,}/1,728",
        str(tot_oid),
    ])
    write_tex_table(
        out_dir / "heldout-table.tex",
        "llrrrrrr",
        ["Difficulty Rung", "Cell", "Correct", "Misattrib. (\\%)", "95\\% Wilson CI", "Other/Amb./Om.", "Target IDs", "Wrong IDs"],
        held_rows,
    )

    block_cond = defaultdict(lambda: defaultdict(list))
    block_rung_cond = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    claim_pairs = defaultdict(lambda: defaultdict(dict))
    for rec in held_runs:
        g, r, c, f = rec["group"], rec["rung"], rec["condition"], rec["model_family"]
        lmap = rec["labels"]
        mis_rate = sum(1 for v in lmap.values() if v == "misattributed") / 2.0
        block_cond[g][c].append(mis_rate)
        block_rung_cond[r][g][c].append(mis_rate)
        for m, v in lmap.items():
            val = 1 if v == "misattributed" else 0
            claim_pairs[r][(g, f, m)][c] = val
            claim_pairs["Overall"][(g, r, f, m)][c] = val

    fc_rows: list[list[str] | str] = []
    for f_key in ("qwen2.5-3b", "llama3.2-3b", "gemma2-2b", "phi4-mini"):
        r1 = held_summary["rungs"]["L1_preserve"]["by_model_family"][f_key]
        r2 = held_summary["rungs"]["L2_lookup_8row"]["by_model_family"][f_key]
        r3 = held_summary["rungs"]["L3_correct_16row"]["by_model_family"][f_key]
        f_mis = int(r1["misattributed"]) + int(r2["misattributed"]) + int(r3["misattributed"])
        f_clm = int(r1["claims"]) + int(r2["claims"]) + int(r3["claims"])
        f_pct = (f_mis / f_clm) * 100.0
        flo, fhi = wilson_ci_pct(f_mis, f_clm)
        fc_rows.append([
            FAMILY_SHORT[f_key],
            f'{r1["misattributed"]}/288 ({r1["misattribution_pct"]:.2f}\\%)',
            f'{r2["misattributed"]}/288 ({r2["misattribution_pct"]:.2f}\\%)',
            f'{r3["misattributed"]}/288 ({r3["misattribution_pct"]:.2f}\\%)',
            f"{f_mis}/864 ({f_pct:.2f}\\%)",
            f"[{flo:.2f}, {fhi:.2f}]",
        ])
    fc_rows.append(r"\midrule")
    r1_tot = held_summary["rungs"]["L1_preserve"]
    r2_tot = held_summary["rungs"]["L2_lookup_8row"]
    r3_tot = held_summary["rungs"]["L3_correct_16row"]
    fc_rows.append([
        "All 4 Model Families",
        f'{r1_tot["misattributed"]}/1,152 ({r1_tot["misattribution_pct"]:.2f}\\%)',
        f'{r2_tot["misattributed"]}/1,152 ({r2_tot["misattribution_pct"]:.2f}\\%)',
        f'{r3_tot["misattributed"]}/1,152 ({r3_tot["misattribution_pct"]:.2f}\\%)',
        f"{tot_mis}/3,456 ({tot_pct:.2f}\\%)",
        f"[{tot_lo:.2f}, {tot_hi:.2f}]",
    ])
    write_tex_table(
        out_dir / "family-table.tex",
        "lrrrrr",
        ["Model Family", "Rung 1 (L1)", "Rung 2 (L2)", "Rung 3 (L3)", "Overall Held-Out", "95\\% Wilson CI"],
        fc_rows,
    )

    contrast_rows: list[list[str] | str] = []
    strata = [
        ("Overall (L1--L3)", held_summary["overall_contrasts"], block_cond, "Overall"),
        ("Rung 1 (L1: 3-row)", held_summary["rungs"]["L1_preserve"]["contrasts"], block_rung_cond["L1_preserve"], "L1_preserve"),
        ("Rung 2 (L2: 8-row)", held_summary["rungs"]["L2_lookup_8row"]["contrasts"], block_rung_cond["L2_lookup_8row"], "L2_lookup_8row"),
        ("Rung 3 (L3: 16-row)", held_summary["rungs"]["L3_correct_16row"]["contrasts"], block_rung_cond["L3_correct_16row"], "L3_correct_16row"),
    ]
    weights_map = {
        "C - A": ({"C": 1, "A": -1}, ("C", "A")),
        "D - C": ({"D": 1, "C": -1}, ("D", "C")),
        "B - A": ({"B": 1, "A": -1}, ("B", "A")),
        "(D - C) - (B - A)": ({"D": 1, "C": -1, "B": -1, "A": 1}, None),
    }
    for s_idx, (s_label, c_list, bmap, c_key) in enumerate(strata):
        groups = sorted(bmap.keys())
        for c_idx, c_obj in enumerate(c_list):
            cname = c_obj["contrast"]
            est_pp = float(c_obj["estimate_pp"])
            boot = c_obj["bootstrap95"]
            boot_str = f"[{boot[0]*100:+.2f}, {boot[1]*100:+.2f}]" if boot else "[+0.00, +0.00]"
            w, pair_c = weights_map[cname]
            diffs = [sum(sum(bmap[g][c]) / len(bmap[g][c]) * wt for c, wt in w.items()) for g in groups]
            p_val = wilcoxon_p(diffs)
            nc_str = "--"
            if pair_c:
                c1, c2 = pair_c
                prs = [(v[c1], v[c2]) for v in claim_pairs[c_key].values()]
                nlo, nhi = newcombe_paired_ci_pp(prs)
                nc_str = f"[{nlo:+.2f}, {nhi:+.2f}]"
            contrast_rows.append([
                s_label if c_idx == 0 else "",
                f"${cname}$",
                f"{est_pp:+.2f} pp",
                boot_str,
                nc_str,
                fmt_p(p_val),
            ])
        if s_idx < len(strata) - 1:
            contrast_rows.append(r"\midrule")

    write_tex_table(
        out_dir / "contrasts-table.tex",
        "llrrrr",
        ["Stratum ($N=36$ blocks)", "Contrast", "Estimate", "Bootstrap 95\\% CI", "Newcombe 95\\% CI", "Wilcoxon $p$"],
        contrast_rows,
    )

    v_fit = json.loads((EVIDENCE / "verifier_fit_v2.json").read_text(encoding="utf-8"))
    best_c = float(v_fit["models"]["V4_logistic_calibrated"]["best_C"])
    best_c_str = f"{best_c:g}"
    ver_eval = json.loads((EVIDENCE / "verifier_eval_heldout_v2.json").read_text(encoding="utf-8"))
    ver_names = {
        "V1_numeric": "V1: Numeric match anywhere",
        "V2_fields_Only": "V2: Number + 5 fields (no anchor)",
        "V3_fields_anchor": "V3: Number + 5 fields + anchor",
        "V4_logistic_calibrated": f"V4: Calibrated L2 logistic ($C={best_c_str}$)",
        "V5_hist_gbdt": "V5: Regularized HistGBDT",
    }
    ver_rows: list[list[str] | str] = []
    vectors = ver_eval["redteam_12_vector"]["vectors"]
    for v_key, v_label in ver_names.items():
        s_row = ver_eval["summary"][v_key]
        acc = int(s_row["accepted"])
        ev = int(s_row["evaluated"])
        w_acc = int(s_row["wrong_accepted"])
        w_av = int(s_row["wrong_available"])
        c_av = ev - w_av
        c_acc = acc - w_acc
        tpr = (c_acc / c_av) * 100.0 if c_av else 0.0
        fpr = (w_acc / w_av) * 100.0 if w_av else 0.0
        bal_acc = 0.5 * (tpr + (100.0 - fpr))

        rt_pos_err, rt_pos_tot, rt_neg_err, rt_neg_tot = 0, 0, 0, 0
        for vec_obj in vectors.values():
            v_res = vec_obj["verifiers"][v_key]
            n_ev = int(v_res["evaluated"])
            if vec_obj["is_positive_vector"]:
                rt_pos_tot += n_ev
                rt_pos_err += n_ev - int(v_res["accepted"])
            else:
                rt_neg_tot += n_ev
                rt_neg_err += int(v_res["accepted"])

        ver_rows.append([
            v_label,
            f"{acc:,}/{ev:,}",
            f"{c_acc:,}/{c_av:,} ({tpr:.1f}\\%)",
            f"{w_acc:,}/{w_av:,} ({fpr:.1f}\\%)",
            f"{bal_acc:.1f}\\%",
            f"{rt_pos_err}/{rt_pos_tot}",
            f"{rt_neg_err}/{rt_neg_tot}",
        ])

    write_tex_table(
        out_dir / "verifier-table.tex",
        "lrrrrrr",
        ["Verifier", "Accepted", "Correct Recall", "Nat. False Acc.", "Bal. Acc.", "RT Rej.", "RT Acc."],
        ver_rows,
    )

    sds = v_fit["training_matrix_stats"]["feature_sds"]
    coefs = v_fit["models"]["V4_logistic_calibrated"]["coefficients"]
    feats = v_fit["features"]
    cv_grid = v_fit["models"]["V4_logistic_calibrated"].get("cv_grid", [])
    best_cv = next((g for g in cv_grid if float(g["C"]) == best_c), None)
    cv_margin = float(best_cv["mean_margin"]) if best_cv else 0.0
    feat_desc = {
        "dataset_agreement": "Exact dataset match between claim and candidate row",
        "split_agreement": "Exact split match (test vs dev)",
        "panel_agreement": "Claim panel matches candidate row panel",
        "method_agreement": "Claim method matches candidate row method",
        "metric_agreement": "Exact metric match (nDCG@10 vs MRR@10)",
        "target_panel_anchor": "Candidate row panel matches authoritative target panel",
        "row_token_coverage": "Symmetric row-token recall in claim (length-invariant)",
        "scaled_absolute_distance": "Scaled numeric gap $\\min(1, |v_{\\text{claim}} - v_{\\text{row}}| / 0.25)$",
        "number_agreement": "Numeric equality at row precision ($\\le 0.5 \\times 10^{-p}$)",
        "precision_agreement": "Claim decimal places $p_{\\text{claim}} \\ge p_{\\text{row}}$ (3 decimals)",
    }
    coef_rows: list[list[str] | str] = []
    for fname, w_val in zip(feats, coefs):
        sd_val = float(sds[fname])
        fname_tex = fname.replace("_", r"\_")
        coef_rows.append([
            fr"\texttt{{{fname_tex}}}",
            feat_desc[fname],
            f"{sd_val:.4f}",
            f"{float(w_val):+.4f}",
        ])
    coef_rows.append(r"\midrule")
    intercept = float(v_fit["models"]["V4_logistic_calibrated"]["intercept"])
    thresh = float(v_fit["models"]["V4_logistic_calibrated"]["threshold"])
    coef_rows.append([
        r"Intercept $\beta_0$ / Cutoff $\tau^*$",
        f"L2 $C={best_c_str}$, 6-fold CV margin ${cv_margin:.4f}$, cutoff $\\tau^* = {thresh:.4f}$",
        "Rank 10/10",
        f"{intercept:+.4f}",
    ])
    write_tex_table(
        out_dir / "coefficients-table.tex",
        "llrr",
        ["Feature", "Operational Definition", "Train SD", "V4 Weight ($\\beta_j$)"],
        coef_rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "paper/generated")
    render(parser.parse_args().out)
