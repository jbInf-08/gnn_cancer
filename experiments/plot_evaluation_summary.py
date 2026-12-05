"""Figure 1: what the TCGA runs in results/comprehensive_comparison.csv show.

Plots every metric on a 0-1 scale next to the score a trivial predictor gets,
so the 99.74% accuracy can be read for what it is: the majority-class rate.

    python experiments/plot_evaluation_summary.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results" / "comprehensive_comparison.csv"
OUT = ROOT / "figures" / "Figure1_Performance_Comparison.png"

# Positive-class prevalence on this task, as stated by the analysis scripts
# ("99.74% Class 0, 0.26% Class 1").
PREVALENCE = 0.0026

INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
SERIES = {"Original": "#2a78d6", "Fixed": "#eb6834"}

PANELS = [
    ("Accuracy", "Accuracy", 1 - PREVALENCE, "always predict negative"),
    ("F1_Score", "F1, positive class", 2 * PREVALENCE / (1 + PREVALENCE), "always predict positive"),
    ("ROC_AUC", "ROC-AUC", 0.5, "random ranking"),
    ("PR_AUC", "PR-AUC", PREVALENCE, "random ranking (= prevalence)"),
]
LABEL_VALUES = {"F1_Score", "PR_AUC"}


def main():
    df = pd.read_csv(CSV)
    df = df[df["Version"].isin(SERIES)]
    models = ["GAT", "GCN", "GraphSAGE"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.edgecolor": AXIS, "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.6), sharey=True, facecolor=SURFACE)
    x = np.arange(len(models))
    width = 0.38

    for ax, (col, title, ref, ref_label) in zip(axes, PANELS):
        ax.set_facecolor(SURFACE)
        for j, (version, color) in enumerate(SERIES.items()):
            vals = [df[(df.Model == m) & (df.Version == version)][col].iloc[0] for m in models]
            offs = (j - 0.5) * width
            bars = ax.bar(x + offs, vals, width - 0.03, color=color, label=version, zorder=3)
            if col in LABEL_VALUES:
                for b, v in zip(bars, vals):
                    ax.annotate(f"{v:.3f}", (b.get_x() + b.get_width() / 2, v),
                                xytext=(0, 3), textcoords="offset points",
                                ha="center", va="bottom", fontsize=8, color=INK_2)
        ax.axhline(ref, color=MUTED, linestyle=(0, (4, 3)), linewidth=1.2, zorder=4)
        ax.set_title(title, color=INK, fontsize=11, loc="left", pad=20)
        ax.text(0, 1.02, f"dashed: {ref_label} = {ref:.4f}", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=8, color=INK_2)
        ax.set_xticks(x, models)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)

    axes[0].set_ylabel("Score (0-1)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False,
               bbox_to_anchor=(0.995, 1.0), fontsize=9, labelcolor=INK_2)
    fig.suptitle("The 99.74% accuracy equals always predicting the negative class",
                 x=0.01, y=0.99, ha="left", fontsize=14, color=INK, fontweight="bold")
    fig.text(0.01, 0.905, "TCGA task, positive class 0.26% of samples. Positive-class F1 and "
             "PR-AUC show how rarely the models find that class.",
             ha="left", fontsize=10, color=INK_2)
    fig.text(0.01, 0.01, "Source: results/comprehensive_comparison.csv ('Original' and 'Fixed' "
             "rows). One run per model, no confidence intervals. Dashed lines: score of a "
             "trivial predictor.", ha="left", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.89))
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=200, facecolor=SURFACE)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
