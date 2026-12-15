from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
TABLES_V2 = HERE / "tables_v2"
V4_DIR = EVIDENCE / "v4_deconfounded"
V5_DIR = EVIDENCE / "v5_prospective"
VER_V5_DIR = EVIDENCE / "verifiers_v5"

DATASETS = ("SciFact", "NFCorpus", "ArguAna", "FiQA", "SCIDOCS", "Quora")
RUNGS = ("L1_preserve", "L2_lookup_8row", "L3_correct_16row")
RUNG_LABELS = ("L1\n(3-row pres.)", "L2\n(8-row ph.)", "L3\n(16-row stale)")

NAVY = "#004D80"
VERMILION = "#A63600"
TEAL = "#006B3C"
PURPLE = "#54278F"
SLATE = "#4A5559"
GOLD = "#B26B00"
CRIMSON = "#8C1D40"
GRID_GRAY = "#D0D7DE"


def wilson_ci_pct(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    return max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


def block_t_ci_pct(block_pcts: list[float]) -> tuple[float, float, float]:
    import numpy as np
    from scipy import stats

    arr = np.asarray(block_pcts, dtype=float)
    mean_v = float(np.mean(arr))
    b = len(arr)
    if b <= 1:
        return mean_v, mean_v, mean_v
    sd = float(np.std(arr, ddof=1))
    half = float(stats.t.ppf(0.975, b - 1)) * sd / math.sqrt(b) if sd > 0 else 0.0
    return mean_v, max(0.0, mean_v - half), min(100.0, mean_v + half)


def assert_no_text_collisions(fig: plt.Figure, fig_name: str, tol_px: float = 1.5) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tracked: list[tuple[str, object]] = []

    for ax_idx, ax in enumerate(fig.axes):
        for kind, txt_obj in (
            ("title", ax.title),
            ("xlabel", ax.xaxis.label),
            ("ylabel", ax.yaxis.label),
        ):
            if txt_obj.get_visible() and txt_obj.get_text().strip():
                tracked.append((f"ax{ax_idx}.{kind}:{txt_obj.get_text()[:22]}", txt_obj.get_window_extent(renderer)))
        x_lo, x_hi = sorted(ax.get_xlim())
        y_lo, y_hi = sorted(ax.get_ylim())
        for xt_pos, txt_obj in zip(ax.get_xticks(), ax.get_xticklabels()):
            if x_lo - 1e-6 <= xt_pos <= x_hi + 1e-6 and txt_obj.get_visible() and txt_obj.get_text().strip():
                tracked.append((f"ax{ax_idx}.xtick:{txt_obj.get_text()[:14]}", txt_obj.get_window_extent(renderer)))
        for yt_pos, txt_obj in zip(ax.get_yticks(), ax.get_yticklabels()):
            if y_lo - 1e-6 <= yt_pos <= y_hi + 1e-6 and txt_obj.get_visible() and txt_obj.get_text().strip():
                tracked.append((f"ax{ax_idx}.ytick:{txt_obj.get_text()[:14]}", txt_obj.get_window_extent(renderer)))
        for t_idx, txt_obj in enumerate(ax.texts):
            if txt_obj.get_visible() and txt_obj.get_text().strip():
                tracked.append((f"ax{ax_idx}.annot{t_idx}:{txt_obj.get_text()[:22]}", txt_obj.get_window_extent(renderer)))
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            tracked.append((f"ax{ax_idx}.legend", leg.get_window_extent(renderer)))
            for lt in leg.get_texts():
                if lt.get_text().strip():
                    tracked.append((f"ax{ax_idx}.legtxt:{lt.get_text()[:18]}", lt.get_window_extent(renderer)))

    for i in range(len(tracked)):
        n1, b1 = tracked[i]
        for j in range(i + 1, len(tracked)):
            n2, b2 = tracked[j]
            if ".legend" in n1 and ".legtxt:" in n2 and n1.split(".")[0] == n2.split(".")[0]:
                continue
            if ".legend" in n2 and ".legtxt:" in n1 and n1.split(".")[0] == n2.split(".")[0]:
                continue
            dx = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
            dy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
            same_axis_xticks = ".xtick:" in n1 and ".xtick:" in n2 and n1.split(".")[0] == n2.split(".")[0]
            min_tick_gap = 2 * fig.dpi / 144
            if same_axis_xticks and dy > 0 and dx > -min_tick_gap:
                raise RuntimeError(f"Adjacent ticks too close in {fig_name}: {n1}, {n2}")
            if dx > tol_px and dy > tol_px:
                raise RuntimeError(
                    f"Text bounding-box collision in {fig_name}: '{n1}' overlaps '{n2}' by ({dx:.1f}px, {dy:.1f}px)"
                )


def _extract_arm_pct(arm_dict: dict) -> tuple[float, int, int]:
    pct = float(
        arm_dict.get(
            "numeric_error_pct",
            arm_dict.get("target_numeric_error_pct", arm_dict.get("any_error_pct", arm_dict.get("error_pct", 0.0))),
        )
    )
    k = int(arm_dict.get("numeric_error", arm_dict.get("target_numeric_error", arm_dict.get("errors", round(pct * 2.4)))))
    n = int(arm_dict.get("claims", arm_dict.get("n_claims", 240)))
    return pct, k, n


def _slot_pct_with_ci(pct: float, n_claims: int) -> tuple[float, float, float]:
    k = round((pct / 100.0) * n_claims)
    lo, hi = wilson_ci_pct(k, n_claims)
    return pct, lo, hi


def _load_study3_plot_data() -> dict:
    ext_path = V5_DIR / "study3_analysis_v5_ext.json"
    base_path = V5_DIR / "study3_analysis_v5.json"
    src = json.loads((ext_path if ext_path.is_file() else base_path).read_text(encoding="utf-8"))

    arms = src.get("arm_summaries", src.get("arms", {}))
    ph_src = arms.get("placeholder", {})
    in_src = arms.get("in_table_stale", arms.get("stale", {}))
    out_src = arms.get("out_of_table_stale")

    ph_all, ph_k, ph_n = _extract_arm_pct(ph_src)
    in_all, in_k, in_n = _extract_arm_pct(in_src)
    has_out = out_src is not None
    if has_out:
        out_all, out_k, out_n = _extract_arm_pct(out_src)
    else:
        out_all, out_k, out_n = 0.0, 0, 240

    slot_map = src.get(
        "row_slot_position_curve",
        src.get("by_target_slot_descriptive_between_block", src.get("by_target_slot", src.get("row_slot_curve", {}))),
    )
    slots = {}
    for skey in ("row_0", "row_6", "row_13"):
        sd = slot_map.get(skey, {})
        n_s = int(sd.get("n_claims_per_arm", 80))
        p_s = float(sd.get("placeholder_error_pct", sd.get("placeholder_pct", 0.0)))
        i_s = float(sd.get("in_table_stale_error_pct", sd.get("stale_error_pct", sd.get("in_table_stale_pct", 0.0))))
        o_s = float(sd.get("out_of_table_stale_error_pct", sd.get("out_of_table_stale_pct", 0.0))) if has_out else None
        slots[skey] = {
            "placeholder": _slot_pct_with_ci(p_s, n_s),
            "in_table_stale": _slot_pct_with_ci(i_s, n_s),
            "out_of_table_stale": _slot_pct_with_ci(o_s, n_s) if o_s is not None else None,
        }

    per_pass = src.get("per_passage_scores", [])
    if per_pass:
        from collections import defaultdict
        cases_p = V5_DIR / ("cases_v5_ext.json" if (V5_DIR / "cases_v5_ext.json").is_file() else "cases_v5.json")
        slot_by_g = {}
        if cases_p.is_file():
            for blk in json.loads(cases_p.read_text(encoding="utf-8"))["blocks"]:
                slot_by_g[blk["group"]] = f"row_{int(blk['target_slot_row_index'])}"
        by_arm_block: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for rec in per_pass:
            arm_k = "in_table_stale" if rec["arm"] == "stale" else rec["arm"]
            err_pct = (
                sum(float(c["fixed16_target_numeric_error"]) for c in rec["target_claims"])
                / max(1, len(rec["target_claims"]))
                * 100.0
            )
            by_arm_block[arm_k][rec["group"]].append(err_pct)

        def _blk_ci_for(arm_k: str, slot_filter: str | None = None) -> tuple[float, float, float]:
            gmap = by_arm_block[arm_k]
            b_means = [
                sum(vs) / len(vs)
                for g, vs in sorted(gmap.items())
                if slot_filter is None or slot_by_g.get(g) == slot_filter
            ]
            return block_t_ci_pct(b_means)

        slots_blk = {}
        for skey in ("row_0", "row_6", "row_13"):
            slots_blk[skey] = {
                "placeholder": _blk_ci_for("placeholder", skey),
                "in_table_stale": _blk_ci_for("in_table_stale", skey),
                "out_of_table_stale": _blk_ci_for("out_of_table_stale", skey) if has_out else None,
            }
        return {
            "has_out": has_out,
            "overall": {
                "placeholder": _blk_ci_for("placeholder"),
                "out_of_table_stale": _blk_ci_for("out_of_table_stale") if has_out else None,
                "in_table_stale": _blk_ci_for("in_table_stale"),
            },
            "slots": slots_blk,
        }

    return {
        "has_out": has_out,
        "overall": {
            "placeholder": (ph_all, *wilson_ci_pct(ph_k, ph_n)),
            "out_of_table_stale": (out_all, *wilson_ci_pct(out_k, out_n)) if has_out else None,
            "in_table_stale": (in_all, *wilson_ci_pct(in_k, in_n)),
        },
        "slots": slots,
    }


def _pick_metric_pair(entry: dict) -> tuple[float, float] | None:
    if not isinstance(entry, dict):
        return None
    for far_k, frr_k in (
        ("unseen_1648_ps_far_pct", "unseen_1648_ps_frr_pct"),
        ("post_strat_far_pct", "post_strat_frr_pct"),
        ("ps_far_pct", "ps_frr_pct"),
        ("ht_far_pct", "ht_frr_pct"),
        ("unseen_post_strat_far_pct", "unseen_post_strat_frr_pct"),
        ("far_pct", "frr_pct"),
        ("unseen_far_pct", "unseen_frr_pct"),
    ):
        if far_k in entry and frr_k in entry and entry[far_k] is not None and entry[frr_k] is not None:
            return float(entry[frr_k]), float(entry[far_k])
    if "fa" in entry and "n_flawed" in entry and "fr" in entry and "n_clean" in entry:
        nf = max(1, int(entry["n_flawed"]))
        nc = max(1, int(entry["n_clean"]))
        return (int(entry["fr"]) / nc) * 100.0, (int(entry["fa"]) / nf) * 100.0
    return None


def _load_verifier_frontier_data() -> tuple[str, list[dict]]:
    v5_path = VER_V5_DIR / "verifier_arena_v5.json"
    if v5_path.is_file():
        v5 = json.loads(v5_path.read_text(encoding="utf-8"))
        cohort = (
            v5.get("S1_unseen_281")
            or v5.get("benchmarks", {}).get("S1_unseen_281")
            or v5.get("cohorts", {}).get("S1_unseen_281")
            or {}
        )
        ver_map = cohort.get("verifiers", cohort) if isinstance(cohort, dict) else {}
        specs = [
            ("V0", ("V0", "V0_token_set_membership"), SLATE, "X", False),
            ("MC (Lin.)", ("MiniCheck_Linearized_050", "MiniCheck_default", "MiniCheck_DeBERTa_Linearized_050"), GOLD, "P", False),
            ("MC (Scoped, Cal. \u03c4)", ("MiniCheck_Scoped_Decontext", "MiniCheck_scoped_decontext", "MiniCheck_Scoped"), "#8A5A00", "D", False),
            ("LLM (0-shot)", ("LLM_Verifier_4Fam_Default", "LLM_Verifier_Balanced_Default", "LLM_Verifier_4fam"), PURPLE, "^", False),
            ("PoLL Jury", ("PoLL_3Fam_Jury", "PoLL_Jury", "PoLL"), "#7A3E9D", "v", False),
            ("LLM (CoT)", ("LLM_Verifier_4Fam_CoT", "LLM_Verifier_CoT", "CoT_Verifier"), CRIMSON, "s", False),
            ("PoT-Ver.", ("PoT_Verifier_4Fam_FailClosed", "PoT_Verifier_4Fam", "PoT_Verifier", "LLM_PoT_Verifier"), NAVY, "o", False),
            ("V4", ("V4", "V4_full_scope_passage_gate"), VERMILION, "p", False),
            ("V5_schema", ("V5_schema_gate", "V5_schema"), TEAL, "*", True),
        ]
        rows = []
        for label, keys, color, marker, is_star in specs:
            found = None
            for k in keys:
                if k in ver_map:
                    found = _pick_metric_pair(ver_map[k])
                    if found is not None:
                        break
            if found is None:
                for k_actual, val in ver_map.items():
                    if any(alias.lower() in k_actual.lower() for alias in keys):
                        found = _pick_metric_pair(val)
                        if found is not None:
                            break
            if found is not None:
                rows.append({
                    "label": label,
                    "frr": found[0],
                    "far": found[1],
                    "color": color,
                    "marker": marker,
                    "highlight": is_star,
                })
        if len(rows) >= 5:
            return "(c) S1 Frontier (n=281)", rows

    ext_ver = json.loads((EVIDENCE / "external-verifier-and-240-audit-v4.json").read_text(encoding="utf-8"))
    ht = ext_ver["horvitz_thompson_and_sample_verifier_comparison"]

    def _u281(m: dict) -> tuple[float, float]:
        if "unseen_281_fa" in m and "unseen_281_fr" in m:
            return (int(m["unseen_281_fr"]) / 134.0) * 100.0, (int(m["unseen_281_fa"]) / 147.0) * 100.0
        return float(m["ht_frr_pct"]), float(m["ht_far_pct"])

    fallback_specs = [
        ("V0 (Set)", ht["V0_token_set_membership"], SLATE, "X", False),
        ("V3 (Panel)", ht["V3_panel_anchor"], NAVY, "s", False),
        ("MiniCheck (0.50)", ht["MiniCheck_DeBERTa_Linearized_050"], GOLD, "P", False),
        ("MiniCheck (CalJ)", ht["MiniCheck_DeBERTa_Linearized_CalJ"], "#8A5A00", "D", False),
        ("LLM-Ver (def)", ht["ZeroShot_CrossFamily_LLM_Verifier_Default"], PURPLE, "^", False),
        ("V4", ht["V4_full_scope_passage_gate"], VERMILION, "o", False),
        ("V4_arth", ht["V4_arth_delta_passive_gate"], TEAL, "*", True),
    ]
    rows = []
    for lbl, m, col, mk, is_star in fallback_specs:
        frr, far = _u281(m)
        rows.append({"label": lbl, "frr": frr, "far": far, "color": col, "marker": mk, "highlight": is_star})
    return "(c) S1 Frontier (n=281)", rows


def render_overview_figure(out_pdf: Path) -> None:
    s1_held = json.loads((TABLES_V2 / "sealed_heldout-summary-v2.json").read_text(encoding="utf-8"))
    s2_cre_path = V4_DIR / "study2-cre-reanalysis.json"
    s2_r3_path = V4_DIR / "study2-round3-reanalysis.json"
    s2_r3 = json.loads((s2_cre_path if s2_cre_path.is_file() else s2_r3_path).read_text(encoding="utf-8"))
    s3_data = _load_study3_plot_data()
    panel_c_title, ver_rows = _load_verifier_frontier_data()

    matplotlib.rcParams.update({
        "font.size": 8.7,
        "axes.titlesize": 8.9,
        "axes.labelsize": 8.6,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(6.34, 3.06), layout="constrained", gridspec_kw={"width_ratios": [1.05, 1.00, 1.12]}
    )
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.04, wspace=0.06)

    c2a_block = s2_r3.get("experiment_2a_cre_reanalysis", s2_r3.get("experiment_2a_round3_reanalysis", {}))
    c2a = c2a_block["cells"]
    # Compute block-clustered 95% t_11 CIs directly for Study 2A cells from raw generations
    import study2_scorer_v4
    s2_cases = {b["group"]: b for b in json.loads((V4_DIR / "cases_v4.json").read_text(encoding="utf-8"))["blocks"]}
    s2_gens = json.loads((V4_DIR / "heldout_raw_generations_v4.json").read_text(encoding="utf-8"))
    s2a_groups = sorted({k.split("::")[1] for k in s2_gens if k.startswith("2A::")})
    s2a_fams = ("qwen2.5-7b", "llama3.1-8b", "mistral-7b", "phi4-mini")
    s2a_block_cis: dict[tuple[str, str], tuple[float, float, float]] = {}
    for dkey in ("preserve", "placeholder", "stale"):
        for sz in ("3row", "8row", "16row"):
            b_vals = []
            for g in s2a_groups:
                blk = s2_cases[g]
                m16 = blk["factorial_2a_tables"]["16row"]
                sw_k = sw_n = 0
                for fam in s2a_fams:
                    sc = study2_scorer_v4.score_passage_v4(s2_gens[f"2A::{g}::{dkey}::{sz}::{fam}"]["revision"], blk["targets"], m16)
                    for lbl_v in sc["labels"].values():
                        sw_n += 1
                        sw_k += int(lbl_v == "misattributed")
                b_vals.append(sw_k / max(1, sw_n) * 100.0)
            s2a_block_cis[(dkey, sz)] = block_t_ci_pct(b_vals)

    xs = [0, 1, 2]
    sizes = ("3row", "8row", "16row")
    series = (
        ("preserve", "S2 Preserve", TEAL, "o", "-", -0.06),
        ("placeholder", "S2 Placeholder", NAVY, "s", "--", 0.0),
        ("stale", "S2 Stale", VERMILION, "^", "-", 0.06),
    )
    ymax_1 = 52.0
    for dkey, lbl, col, mk, ls, off in series:
        ys, lo_e, hi_e, x_off = [], [], [], []
        for idx, sz in enumerate(sizes):
            pct, lo, hi = s2a_block_cis[(dkey, sz)]
            ymax_1 = max(ymax_1, hi + 6.0)
            x_off.append(xs[idx] + off)
            ys.append(pct)
            lo_e.append(max(0.0, pct - lo))
            hi_e.append(max(0.0, hi - pct))
        ax1.errorbar(
            x_off, ys, yerr=[lo_e, hi_e], label=lbl, color=col, marker=mk,
            linestyle=ls, linewidth=1.35, markersize=4.4, capsize=2.0,
        )

    bg1_pts = [float(c2a[f"stale__{sz}"]["exact_stale_bg1_retention_pct"]) for sz in sizes]
    ax1.plot(xs, bg1_pts, label="S2 bg1 kept", color=GOLD, marker="v", linestyle="-.", linewidth=1.2, markersize=4.2)

    s1_by_r: dict[str, list[int]] = {}
    for c in s1_held["cells"]:
        r = c["rung"]
        s1_by_r.setdefault(r, [0, 0])
        s1_by_r[r][0] += int(c["misattributed"])
        s1_by_r[r][1] += int(c["claims"])
    s1_pts = [
        s1_by_r["L1_preserve"][0] / s1_by_r["L1_preserve"][1] * 100.0,
        s1_by_r["L2_lookup_8row"][0] / s1_by_r["L2_lookup_8row"][1] * 100.0,
        s1_by_r["L3_correct_16row"][0] / s1_by_r["L3_correct_16row"][1] * 100.0,
    ]
    ax1.plot(
        xs, s1_pts, label="S1 ladder", color=SLATE, marker="D",
        markerfacecolor="white", markeredgewidth=1.1, linestyle=":", linewidth=1.2, markersize=4.3,
    )
    ax1.set_xticks(xs, ["3", "8", "16"])
    ax1.set_xlim(-0.22, 2.22)
    ax1.set_xlabel("Displayed rows")
    ax1.set_ylabel("Claim rate (%)")
    ax1.set_ylim(-2.5, min(100.0, math.ceil(ymax_1 / 10.0) * 10.0))
    ax1.set_title("(a) S1 and S2A", fontweight="bold", pad=8)
    ax1.grid(axis="y", color=GRID_GRAY, linestyle=":", linewidth=0.65)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(
        frameon=False, loc="upper center", bbox_to_anchor=(0.30, -0.34),
        ncols=2, columnspacing=0.38, handlelength=1.15, handletextpad=0.22, borderaxespad=0.0,
    )

    xg = [0.0, 1.25, 2.35, 3.45]
    xlabels_b = ["All", "R0", "R6", "R13"]
    has_out = s3_data["has_out"]
    if has_out:
        arm_defs = [
            ("placeholder", "W1 Ph.", NAVY, "", -0.27, 0.25),
            ("in_table_stale", "W1 In", VERMILION, "..", 0.0, 0.25),
            ("out_of_table_stale", "W2 Out", GOLD, "//", 0.27, 0.25),
        ]
    else:
        arm_defs = [
            ("placeholder", "Placeholder", NAVY, "", -0.17, 0.31),
            ("in_table_stale", "In-tbl stale", VERMILION, "..", 0.17, 0.31),
        ]

    ymax_2 = 88.0
    for akey, albl, acol, ahatch, off, bar_w in arm_defs:
        ov_pct, ov_lo, ov_hi = s3_data["overall"][akey]
        s0_pct, s0_lo, s0_hi = s3_data["slots"]["row_0"][akey]
        s6_pct, s6_lo, s6_hi = s3_data["slots"]["row_6"][akey]
        s13_pct, s13_lo, s13_hi = s3_data["slots"]["row_13"][akey]
        vals = [ov_pct, s0_pct, s6_pct, s13_pct]
        los = [ov_lo, s0_lo, s6_lo, s13_lo]
        his = [ov_hi, s0_hi, s6_hi, s13_hi]
        pos = [x + off for x in xg]
        ymax_2 = max(ymax_2, max(his) + 6.0)
        ax2.bar(
            pos, vals, width=bar_w, label=albl, color=acol,
            edgecolor="white", linewidth=0.5, hatch=ahatch, zorder=3,
        )
        ax2.errorbar(
            pos, vals,
            yerr=[[max(0.0, v - lo) for v, lo in zip(vals, los)], [max(0.0, hi - v) for v, hi in zip(vals, his)]],
            fmt="none", ecolor="#1F2426", elinewidth=0.85, capsize=1.7, zorder=4,
        )

    ax2.axvline(0.68, color="#9AA5B1", linestyle="--", linewidth=0.75, zorder=2)
    ax2.set_xticks(xg, xlabels_b)
    ax2.set_xlim(-0.55, 4.05)
    ax2.set_xlabel("Pooled (B=30) vs. slot (B=10)")
    ax2.set_ylabel("Non-correct claims (%)")
    ax2.set_ylim(0.0, min(100.0, math.ceil(ymax_2 / 10.0) * 10.0))
    ax2.set_title("(b) S3 by row slot", fontweight="bold", pad=8)
    ax2.grid(axis="y", color=GRID_GRAY, linestyle=":", linewidth=0.65, zorder=0)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(
        frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.34),
        ncols=2, columnspacing=0.4, handlelength=1.1, handletextpad=0.25, borderaxespad=0.0,
    )

    max_frr = 55.0
    for row in ver_rows:
        x = row["frr"]
        y = row["far"]
        max_frr = max(max_frr, x + 9.0)
        sz = 72 if row["highlight"] else 36
        ax3.scatter(
            [x], [y], color=row["color"], marker=row["marker"], s=sz,
            label=row["label"], zorder=5 if row["highlight"] else 4,
            edgecolors="white", linewidths=0.5,
        )

    v0_row = next((r for r in ver_rows if r["label"].startswith("V0")), None)
    best_row = next((r for r in ver_rows if r["highlight"]), None)
    if v0_row is not None and v0_row["far"] >= 70.0:
        ax3.annotate(
            "V0", (v0_row["frr"], v0_row["far"]),
            xytext=(7, -3), textcoords="offset points",
            fontsize=8.4, color=SLATE, fontweight="bold",
        )
    if best_row is not None and best_row["far"] <= 20.0:
        ax3.annotate(
            best_row["label"], (best_row["frr"], best_row["far"]),
            xytext=(7, -3), textcoords="offset points",
            fontsize=8.4, color=TEAL, fontweight="bold",
        )

    ax3.set_xlabel("Clean false rejection, FRR (%)")
    ax3.set_ylabel("False acceptance, FAR (%)")
    ax3.set_xlim(-5.0, min(105.0, max_frr))
    ax3.set_ylim(-6.0, 105.0)
    ax3.set_title(panel_c_title, fontweight="bold", pad=8)
    ax3.grid(True, color=GRID_GRAY, linestyle=":", linewidth=0.65)
    ax3.spines[["top", "right"]].set_visible(False)
    ax3.legend(
        frameon=False, loc="upper center", bbox_to_anchor=(0.58, -0.34),
        ncols=2, columnspacing=0.38, handletextpad=0.18, borderaxespad=0.0,
    )

    assert_no_text_collisions(fig, out_pdf.name)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_pdf, bbox_inches="tight", pad_inches=0.03,
        metadata={"CreationDate": None, "ModDate": None, "Author": "Anonymous"},
    )
    plt.close(fig)


def render_s1_diagnostics_v4(out_dir: Path) -> None:
    manifest = json.loads((EVIDENCE / "cases_v2.json").read_text(encoding="utf-8"))
    heldout = [c for c in manifest["cases"] if c["split_role"] == "sealed_heldout"]
    ordered = sorted(heldout, key=lambda c: (DATASETS.index(c["dataset"]), c["group"]))
    held = json.loads((TABLES_V2 / "sealed_heldout-summary-v2.json").read_text(encoding="utf-8"))
    cells_by_key = {(r["rung"], r["condition"]): r for r in held["cells"]}
    fam_by_key = {(r["rung"], r["model_family"]): r for r in held["families"]}

    matplotlib.rcParams.update({
        "font.size": 8.6,
        "axes.titlesize": 8.9,
        "axes.labelsize": 8.6,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 8.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })

    fig1, axg = plt.subplots(figsize=(6.24, 3.32), layout="constrained")
    axg.axvspan(0.003, 0.025, color=NAVY, alpha=0.11, zorder=0)
    axg.axvspan(0.075, 0.220, color=VERMILION, alpha=0.11, zorder=0)
    axg.axvline(0.003, color=NAVY, linestyle=":", linewidth=0.8, zorder=1)
    axg.axvline(0.025, color=NAVY, linestyle=":", linewidth=0.8, zorder=1)
    axg.axvline(0.075, color=VERMILION, linestyle="--", linewidth=0.8, zorder=1)
    axg.axvline(0.220, color=VERMILION, linestyle="--", linewidth=0.8, zorder=1)

    for idx, case in enumerate(ordered):
        n_gap = abs(float(case["signed_gaps"]["near"]))
        f_gap = abs(float(case["signed_gaps"]["far"]))
        sign_str = "\u2212" if case["decoy_direction"] == "-" else case["decoy_direction"]
        axg.plot([n_gap, f_gap], [idx, idx], color=SLATE, linewidth=0.9, zorder=2)
        axg.scatter(n_gap, idx, marker="o", s=20, color=NAVY, edgecolors="white", linewidths=0.4, zorder=3)
        axg.scatter(f_gap, idx, marker="s", s=22, color=VERMILION, edgecolors="white", linewidths=0.4, zorder=3)
        axg.text(f_gap + 0.0042, idx, sign_str, va="center", ha="left", fontsize=8.4, color="#1F2426", fontweight="bold")

    centers = []
    for ds in DATASETS:
        locs = [i for i, c in enumerate(ordered) if c["dataset"] == ds]
        if locs:
            centers.append((sum(locs) / len(locs), f"{ds} (n=6, 3+/3\u2212)"))
            if locs[-1] < len(ordered) - 1:
                axg.axhline(locs[-1] + 0.5, color=GRID_GRAY, linewidth=0.8, zorder=1)

    axg.set_yticks([c[0] for c in centers], [c[1] for c in centers])
    axg.set(
        xlim=(0.0, 0.242),
        ylim=(len(ordered) - 0.2, -0.8),
        xlabel="Absolute distance to target BM25 score (nDCG@10; + / \u2212 denotes signed decoy direction)",
    )
    axg.set_title("(a) Paired Near vs. Far BM25 Decoy Gaps Across 36 Study 1 Held-Out Blocks", fontweight="bold", pad=6)
    axg.spines[["top", "right", "left"]].set_visible(False)
    axg.tick_params(axis="y", length=0)
    axg.legend(
        handles=[
            Line2D([], [], marker="o", color=NAVY, linestyle="none", markersize=5.5, label="Near [0.003, 0.025]"),
            Line2D([], [], marker="s", color=VERMILION, linestyle="none", markersize=5.5, label="Far [0.075, 0.220]"),
            Line2D([0], [0], color=SLATE, linewidth=1.1, label="Paired block gap (18+ / 18\u2212)"),
        ],
        frameon=False,
        ncols=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
    )
    assert_no_text_collisions(fig1, "gaps_v4.pdf")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig1.savefig(
        out_dir / "gaps_v4.pdf", bbox_inches="tight", pad_inches=0.03,
        metadata={"CreationDate": None, "ModDate": None, "Author": "Anonymous"},
    )
    plt.close(fig1)

    fig2, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.30, 2.86), layout="constrained", gridspec_kw={"width_ratios": [0.95, 1.05]}
    )
    fig2.get_layout_engine().set(w_pad=0.08, h_pad=0.06, wspace=0.05)
    cond_styles = {
        "A": ("Far, no ID (A)", NAVY, "o", "-"),
        "B": ("Far + ID [R-...] (B)", TEAL, "^", "--"),
        "C": ("Near, no ID (C)", VERMILION, "s", "-"),
        "D": ("Near + ID [R-...] (D)", PURPLE, "D", "--"),
    }
    x_positions = [0, 1, 2]
    offsets = {"A": -0.075, "B": -0.025, "C": 0.025, "D": 0.075}
    max_ax1 = 0.0
    for cond, (label, color, marker, ls) in cond_styles.items():
        xs, ys, yerr_low, yerr_high = [], [], [], []
        for idx, rung in enumerate(RUNGS):
            cell = cells_by_key[(rung, cond)]
            k, n = int(cell["misattributed"]), int(cell["claims"])
            rate_pct = (k / n) * 100.0
            lo, hi = wilson_ci_pct(k, n)
            max_ax1 = max(max_ax1, hi)
            xs.append(x_positions[idx] + offsets[cond])
            ys.append(rate_pct)
            yerr_low.append(max(0.0, rate_pct - lo))
            yerr_high.append(max(0.0, hi - rate_pct))
        ax1.errorbar(
            xs, ys, yerr=[yerr_low, yerr_high], label=label, color=color,
            marker=marker, linestyle=ls, linewidth=1.35, markersize=4.8, capsize=2.1,
        )
    ax1.set_xticks(x_positions, RUNG_LABELS)
    ax1.set_xlabel("Study 1 composite ladder rung")
    ax1.set_ylabel("Misattributed claims (%)")
    ax1.set_ylim(-2.0, min(100.0, max(55.0, math.ceil((max_ax1 + 8.0) / 10.0) * 10.0)))
    ax1.set_title("(b) Composite Escalation by Rung & Cell", fontweight="bold", pad=6)
    ax1.grid(axis="y", color=GRID_GRAY, linestyle=":", linewidth=0.7)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(
        frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.37),
        ncols=2, columnspacing=0.75, handletextpad=0.35,
    )

    families = [
        ("qwen2.5-7b", "Qwen2.5\n7B"),
        ("llama3.1-8b", "Llama 3.1\n8B"),
        ("mistral-7b", "Mistral\n7B"),
        ("phi4-mini", "Phi-4\n3.8B"),
    ]
    rung_tot_pct = {}
    for r in RUNGS:
        rm = sum(int(fam_by_key[(r, f[0])]["misattributed"]) for f in families)
        rn = sum(int(fam_by_key[(r, f[0])]["claims"]) for f in families)
        rung_tot_pct[r] = rm / rn * 100.0

    rung_colors = {
        "L1_preserve": (f"L1 ({rung_tot_pct['L1_preserve']:.1f}%)", SLATE, "//"),
        "L2_lookup_8row": (f"L2 ({rung_tot_pct['L2_lookup_8row']:.1f}%)", NAVY, ""),
        "L3_correct_16row": (f"L3 ({rung_tot_pct['L3_correct_16row']:.1f}%)", VERMILION, ".."),
    }
    width = 0.25
    fx = list(range(len(families)))
    max_ax2 = 0.0
    for r_idx, rung in enumerate(RUNGS):
        r_label, r_color, r_hatch = rung_colors[rung]
        vals, err_lo, err_hi, pos = [], [], [], []
        for f_idx, (f_key, _) in enumerate(families):
            f_cell = fam_by_key[(rung, f_key)]
            k, n = int(f_cell["misattributed"]), int(f_cell["claims"])
            pct = (k / n) * 100.0
            lo, hi = wilson_ci_pct(k, n)
            max_ax2 = max(max_ax2, hi)
            vals.append(pct)
            err_lo.append(max(0.0, pct - lo))
            err_hi.append(max(0.0, hi - pct))
            pos.append(f_idx + (r_idx - 1) * width)
        ax2.bar(pos, vals, width=width, label=r_label, color=r_color, edgecolor="white", linewidth=0.6, hatch=r_hatch)
        ax2.errorbar(pos, vals, yerr=[err_lo, err_hi], fmt="none", ecolor="#1F2426", elinewidth=0.9, capsize=1.9)

    ax2.set_xticks(fx, [f[1] for f in families])
    ax2.set_xlim(-0.42, 3.42)
    ax2.set_xlabel("Open-weight LLM family (Q4_K_M)")
    ax2.set_ylabel("Misattributed claims (%)")
    ax2.set_ylim(-2.0, min(100.0, max(55.0, math.ceil((max_ax2 + 8.0) / 10.0) * 10.0)))
    ax2.set_title("(c) Escalation Across 4 LLM Families", fontweight="bold", pad=6)
    ax2.grid(axis="y", color=GRID_GRAY, linestyle=":", linewidth=0.7)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(
        handles=[
            Patch(facecolor=SLATE, edgecolor="white", hatch="//", label=f"L1 ({rung_tot_pct['L1_preserve']:.1f}%)"),
            Patch(facecolor=NAVY, edgecolor="white", label=f"L2 ({rung_tot_pct['L2_lookup_8row']:.1f}%)"),
            Patch(facecolor=VERMILION, edgecolor="white", hatch="..", label=f"L3 ({rung_tot_pct['L3_correct_16row']:.1f}%)"),
        ],
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.37),
        ncols=3,
        columnspacing=0.6,
        handletextpad=0.3,
    )
    assert_no_text_collisions(fig2, "phase_transition_v4.pdf")
    fig2.savefig(
        out_dir / "phase_transition_v4.pdf", bbox_inches="tight", pad_inches=0.03,
        metadata={"CreationDate": None, "ModDate": None, "Author": "Anonymous"},
    )
    plt.close(fig2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "paper/generated_v4/study1_study2_overview.pdf")
    args = parser.parse_args()
    render_overview_figure(args.out)
    render_s1_diagnostics_v4(args.out.parent)


if __name__ == "__main__":
    main()
