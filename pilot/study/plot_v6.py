"""Draw the manuscript figures using the verified v6 analysis receipt."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from render_v6 import AGG, ARM_NAMES, OUT, SCI, STUDIES, BoundEvidence, model_label

COLORS = ("#365e81", "#8f512e", "#347763")


def save(fig, name):
    fig.savefig(OUT / name, metadata={"CreationDate": None, "ModDate": None, "Creator": "Matplotlib"})
    plt.close(fig)


def main():
    src = BoundEvidence()
    scigen, agg = src.json(SCI), src.json(AGG)
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 2, figsize=(6.15, 2.55), layout="constrained")
    for ax, (key, name, scale) in zip(axes, [("target_recovered_pct", "Target recovered (%)", 1),
                                           ("masked_rouge_l", "Number-masked ROUGE-L", 100)]):
        for y, (arm, label) in enumerate(ARM_NAMES.items()):
            value = scigen["arm_summary"][arm][key]
            ax.barh(y, value * scale, color=COLORS[y], height=0.48)
            ax.text(3 if value*scale > 45 else value*scale+2, y,
                    f"{value:.1f}" if scale == 1 else f"{value:.3f}",
                    va="center", color="white" if value*scale > 45 else "black")
        ax.set(xlim=(0, 101), yticks=range(3), xlabel=name)
        ax.set_yticklabels(list(ARM_NAMES.values()) if ax is axes[0] else [])
        ax.set_xticks([0, 50, 100], ["0", "50", "100"] if scale == 1 else ["0", "0.5", "1"])
        ax.invert_yaxis()
    save(fig, "scigen-figure.pdf")
    configs = agg["configurations"]
    fig, ax = plt.subplots(figsize=(6.15, 0.57*len(configs)+1.65), layout="constrained")
    for y, (_, config) in enumerate(configs.items()):
        for i, study in enumerate(STUDIES):
            c = config["contrasts"][study]
            low, high = c["paired_bootstrap_95_pp"]
            position = y + (i-1)*0.23
            ax.hlines(position, low, high, color=COLORS[i])
            ax.plot(c["difference_pp"], position, marker=["o","s","^"][i], color=COLORS[i], ms=4)
    ax.set_yticks(range(len(configs)), [model_label(k,v) for k,v in configs.items()])
    ax.invert_yaxis()
    ax.axvline(0, color="0.55", lw=0.8, linestyle="--")
    ax.set_xlabel("Paired difference (percentage points)")
    handles = [Line2D([], [], color=c, marker=m, label=label) for c, m, label in
               zip(COLORS, ["o","s","^"], ["Wave 1 error", "3C target-slot stale", "SciGen donor"])]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.48, 1), ncols=3, frameon=False, fontsize=9)
    save(fig, "checkpoint-figure.pdf")


if __name__ == "__main__":
    main()
