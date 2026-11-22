from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
TABLES_V2 = HERE / "tables_v2"
DATASETS = ("SciFact", "NFCorpus", "ArguAna", "FiQA", "SCIDOCS", "Quora")
RUNGS = ("L1_preserve", "L2_lookup_8row", "L3_correct_16row")
RUNG_LABELS = ("Rung 1: L1\n(3-row preserve)", "Rung 2: L2\n(8-row lookup)", "Rung 3: L3\n(16-row correct)")
NAVY = "#004D80"
VERMILION = "#A63600"
TEAL = "#005A32"
PURPLE = "#54278F"
SLATE = "#4A5559"
GRID_GRAY = "#CBD2D6"


def wilson_ci_pct(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    return max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


def plot_gaps(cases_path: Path, out_path: Path) -> None:
    manifest = json.loads(cases_path.read_text(encoding="utf-8"))
    heldout = [c for c in manifest["cases"] if c["split_role"] == "sealed_heldout"]
    ordered = sorted(heldout, key=lambda c: (DATASETS.index(c["dataset"]), c["group"]))

    matplotlib.rcParams.update({
        "font.size": 9.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })
    fig, ax = plt.subplots(figsize=(7.2, 4.4), layout="constrained")
    ax.axvspan(0.003, 0.025, color=NAVY, alpha=0.11, zorder=0)
    ax.axvspan(0.075, 0.220, color=VERMILION, alpha=0.11, zorder=0)
    ax.axvline(0.003, color=NAVY, linestyle=":", linewidth=0.8, zorder=1)
    ax.axvline(0.025, color=NAVY, linestyle=":", linewidth=0.8, zorder=1)
    ax.axvline(0.075, color=VERMILION, linestyle="--", linewidth=0.8, zorder=1)
    ax.axvline(0.220, color=VERMILION, linestyle="--", linewidth=0.8, zorder=1)

    for idx, case in enumerate(ordered):
        n_gap = abs(float(case["signed_gaps"]["near"]))
        f_gap = abs(float(case["signed_gaps"]["far"]))
        sign_str = "\u2212" if case["decoy_direction"] == "-" else case["decoy_direction"]
        ax.plot([n_gap, f_gap], [idx, idx], color=SLATE, linewidth=0.95, zorder=2)
        ax.scatter(n_gap, idx, marker="o", s=24, color=NAVY, edgecolors="white", linewidths=0.4, zorder=3)
        ax.scatter(f_gap, idx, marker="s", s=26, color=VERMILION, edgecolors="white", linewidths=0.4, zorder=3)
        ax.text(f_gap + 0.0035, idx, sign_str, va="center", ha="left", fontsize=7.5, color="#1F2426", fontweight="bold")

    centers = []
    for ds in DATASETS:
        locs = [i for i, c in enumerate(ordered) if c["dataset"] == ds]
        if locs:
            centers.append((sum(locs) / len(locs), f"{ds}\n(n=6, 3+/3\u2212)"))
            if locs[-1] < len(ordered) - 1:
                ax.axhline(locs[-1] + 0.5, color=GRID_GRAY, linewidth=0.8, zorder=1)

    ax.set_yticks([c[0] for c in centers], [c[1] for c in centers])
    ax.set(
        xlim=(0.0, 0.236),
        ylim=(len(ordered) - 0.3, -0.7),
        xlabel="Absolute distance to target BM25 score (nDCG@10; + / \u2212 indicates signed decoy direction)",
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(
        handles=[
            Line2D([], [], marker="o", color=NAVY, linestyle="none", markersize=6, label="Near decoy [0.003, 0.025]"),
            Line2D([], [], marker="s", color=VERMILION, linestyle="none", markersize=6, label="Far decoy [0.075, 0.220]"),
            Line2D([0], [0], color=SLATE, linewidth=1.1, label="Within-block paired gap (18+ / 18\u2212)"),
        ],
        frameon=False,
        ncols=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.11),
        fontsize=8.5,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def plot_phase_transition(summary_path: Path, out_path: Path) -> None:
    held = json.loads(summary_path.read_text(encoding="utf-8"))
    cells_by_key = {(r["rung"], r["condition"]): r for r in held["cells"]}
    fam_by_key = {(r["rung"], r["model_family"]): r for r in held["families"]}

    matplotlib.rcParams.update({
        "font.size": 9.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.4), layout="constrained")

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
            xs,
            ys,
            yerr=[yerr_low, yerr_high],
            label=label,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=1.5,
            markersize=5.5,
            capsize=2.5,
        )

    ax1.set_xticks(x_positions, RUNG_LABELS)
    ax1.set_ylabel("Misattributed claims (% of 288 / cell)")
    y_top1 = min(100.0, max(35.0, math.ceil((max_ax1 + 14.0) / 10.0) * 10.0))
    ax1.set_ylim(-2.0, y_top1)
    ax1.set_title("(a) Task-demand escalation by rung and cell", fontsize=9.5, fontweight="bold")
    ax1.grid(axis="y", color=GRID_GRAY, linestyle=":", linewidth=0.7)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(frameon=False, loc="upper left", fontsize=7.8)

    families = [
        ("qwen2.5-7b", "Qwen2.5\n7B"),
        ("llama3.1-8b", "Llama-3.1\n8B"),
        ("mistral-7b", "Mistral\n7B"),
        ("phi4-mini", "Phi-4-Mini\n3.8B"),
    ]
    rung_tot_pct = {}
    for r in RUNGS:
        rm = sum(int(fam_by_key[(r, f[0])]["misattributed"]) for f in families)
        rn = sum(int(fam_by_key[(r, f[0])]["claims"]) for f in families)
        rung_tot_pct[r] = rm / rn * 100.0

    rung_colors = {
        "L1_preserve": (f"Rung 1 (L1: {rung_tot_pct['L1_preserve']:.2f}%)", SLATE, "//"),
        "L2_lookup_8row": (f"Rung 2 (L2: {rung_tot_pct['L2_lookup_8row']:.2f}%)", NAVY, ""),
        "L3_correct_16row": (f"Rung 3 (L3: {rung_tot_pct['L3_correct_16row']:.2f}%)", VERMILION, ".."),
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
        ax2.bar(
            pos,
            vals,
            width=width,
            label=r_label,
            color=r_color,
            edgecolor="white",
            linewidth=0.6,
            hatch=r_hatch,
        )
        ax2.errorbar(
            pos,
            vals,
            yerr=[err_lo, err_hi],
            fmt="none",
            ecolor="#1F2426",
            elinewidth=1.0,
            capsize=2.0,
        )

    ax2.set_xticks(fx, [f[1] for f in families])
    ax2.set_ylabel("Misattributed claims (% of 288 / model-rung)")
    y_top2 = min(100.0, max(35.0, math.ceil((max_ax2 + 16.0) / 10.0) * 10.0))
    ax2.set_ylim(-2.0, y_top2)
    ax2.set_title("(b) Susceptibility across 4 open-weights families", fontsize=9.5, fontweight="bold")
    ax2.grid(axis="y", color=GRID_GRAY, linestyle=":", linewidth=0.7)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(
        handles=[
            Patch(facecolor=SLATE, edgecolor="white", hatch="//", label=f"Rung 1 (L1: {rung_tot_pct['L1_preserve']:.2f}%)"),
            Patch(facecolor=NAVY, edgecolor="white", label=f"Rung 2 (L2: {rung_tot_pct['L2_lookup_8row']:.2f}%)"),
            Patch(facecolor=VERMILION, edgecolor="white", hatch="..", label=f"Rung 3 (L3: {rung_tot_pct['L3_correct_16row']:.2f}%)"),
        ],
        frameon=False,
        loc="upper left",
        fontsize=7.8,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.06, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=EVIDENCE / "cases_v2.json")
    parser.add_argument("--summary", type=Path, default=TABLES_V2 / "sealed_heldout-summary-v2.json")
    parser.add_argument("--out-dir", type=Path, default=HERE / "paper/generated")
    args = parser.parse_args()

    gaps_pdf = args.out_dir / "gaps.pdf"
    pt_pdf = args.out_dir / "phase_transition.pdf"
    plot_gaps(args.cases, gaps_pdf)
    plot_phase_transition(args.summary, pt_pdf)

    overleaf_dir = HERE / "deliverables/overleaf-project-files"
    if overleaf_dir.exists():
        shutil.copyfile(gaps_pdf, overleaf_dir / "revision-study-gaps.pdf")
        shutil.copyfile(gaps_pdf, overleaf_dir / "gaps.pdf")
        shutil.copyfile(pt_pdf, overleaf_dir / "phase_transition.pdf")


if __name__ == "__main__":
    main()
