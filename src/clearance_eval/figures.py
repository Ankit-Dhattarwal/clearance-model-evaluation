"""Render study figures from aggregate tables only."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from .snapshots import output_dir

INK = "#152f45"
TEAL = "#007870"
RUST = "#b64921"
GRAY = "#667c91"
plt.rcParams.update({"font.size": 10, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": "#adc1d0"})
LABELS = {"exact_l1": "Absolute loss", "extra_trees": "Extra Trees",
          "substitute": "Substitution", "one_sided": "One-sided",
          "tobit": "Tobit", "tobit_half": "Tobit ×0.5", "tobit_wide": "Tobit ×1.5"}


def export(fig, destination: Path):
    for suffix in (".png", ".pdf"):
        fig.savefig(destination.with_suffix(suffix), dpi=320, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def public():
    out = output_dir("expansion")
    cov = pd.read_csv(out / "coverage.csv")
    piv = cov.pivot(index="endpoint", columns="split", values="fraction").sort_values("test")
    names = {"Caco-2 Permeability Efflux": "Caco-2 efflux", "Caco-2 Permeability Papp A>B": "Caco-2 Papp"}
    fig, ax = plt.subplots(figsize=(7.1, 3.3))
    ys = np.arange(len(piv))
    ax.hlines(ys, piv.train, piv.test, color="#beced1", lw=2)
    ax.scatter(piv.train, ys, label="Training", color=GRAY, marker="s", s=32, zorder=3)
    ax.scatter(piv.test, ys, label="Test", color=RUST, s=31, zorder=4)
    ax.set_yticks(ys, [names.get(v,v) for v in piv.index])
    ax.set_xlim(-.005, .255)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="x", alpha=.18)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Fraction of reported assay results recorded as inequalities")
    ax.legend(loc="lower right", frameon=False)
    export(fig, out / "coverage")
    ranges = pd.read_csv(out / "ranges.csv")
    ranges = ranges[(ranges.design == "official") & (ranges.reference == "exact_l2")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.8), sharey=True, sharex=True)
    methods = list(LABELS)
    for ax, (ep, frame) in zip(axes, ranges.groupby("endpoint"), strict=True):
        ax.set_title(ep, loc="left", color=INK, weight="bold", fontsize=11)
        table = frame.set_index("method").loc[methods]
        ys = -np.arange(len(table))
        ax.axvline(0, color=GRAY, lw=1, ls="--")
        ax.hlines(ys, table.low, table.high, lw=3, color=TEAL)
        ax.scatter(table.low, ys, marker="|", s=45, color=TEAL)
        ax.scatter(table.high, ys, marker="|", s=45, color=TEAL)
        ax.scatter(table.exact_delta, ys+0.17, marker="D", color=RUST, s=20)
        ax.set_yticks(ys, [LABELS[m] for m in methods])
        ax.grid(axis="x", alpha=.14)
        ax.tick_params(axis="y", length=0)
        ax.set_xticks([-.06, -.04, -.02, 0.])
        ax.set_xlim(-.063,.013)
    handles = [Line2D([0],[0],color=TEAL,lw=3,label="All reports, feasible difference"),
               Line2D([0],[0],marker="D",color=RUST,ls="",label="Exact reports only")]
    fig.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(.5,.01), ncol=2, fontsize=9)
    fig.supxlabel("MAE difference from squared loss on log₁₀(1 + clearance)", y=.07, fontsize=10)
    fig.subplots_adjust(bottom=.22)
    export(fig, out / "model_ranges")


if __name__ == "__main__":
    public()
