import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
DATASETS = ("SciFact", "NFCorpus", "ArguAna")


def plot(path, out):
    with path.open(encoding="utf-8", newline="") as stream:
        cases = list(csv.DictReader(stream))
    ordered = sorted(cases, key=lambda row: (DATASETS.index(row["dataset"]), row["group"]))
    near, far = "#00746e", "#854908"
    matplotlib.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "savefig.dpi": 200})
    fig, ax = plt.subplots(figsize=(7.0, 3.1), layout="constrained")
    ax.axvspan(.005, .030, color=near, alpha=.10)
    ax.axvspan(.080, .200, color=far, alpha=.10)
    for i, row in enumerate(ordered):
        n, f = (float(row[f"absolute_{regime}_gap"]) for regime in ("near", "far"))
        ax.plot([n, f], [i, i], color="#9ca8ac", linewidth=.65, zorder=1)
        ax.scatter(n, i, marker="o", s=17, color=near, zorder=2)
        ax.scatter(f, i, marker="s", s=18, color=far, zorder=2)
    centers = []
    for dataset in DATASETS:
        locations = [i for i, row in enumerate(ordered) if row["dataset"] == dataset]
        if locations:
            centers.append((sum(locations) / len(locations), dataset))
            if locations[-1] < len(ordered) - 1:
                ax.axhline(locations[-1] + .5, color="#d4d8d9", linewidth=.7)
    ax.set_yticks([x for x, _ in centers], [label for _, label in centers])
    ax.set(xlim=(0, .206), ylim=(len(ordered) - .35, -.65),
           xlabel="Absolute distance to target BM25 score (nDCG@10)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[
        Line2D([], [], marker="o", color=near, linestyle="none", label="Near decoy"),
        Line2D([], [], marker="s", color=far, linestyle="none", label="Far decoy"),
    ], frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(.5, 1.14))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", type=Path, default=HERE / "tables/heldout-groups.csv")
    parser.add_argument("--out", type=Path, default=HERE / "paper/generated/gaps.pdf")
    args = parser.parse_args()
    plot(args.groups, args.out)
