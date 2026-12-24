from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

out = Path(__file__).resolve().parents[1] / "results/followup"
a = pd.read_csv(out / "allocation.csv")
b = pd.read_csv(out / "limited.csv")
fig, axs = plt.subplots(1, 2, figsize=(8, 3.05), sharey=True)
for ax, (name, label) in zip(
    axs, [("original", "ExpansionRx"), ("novel", "ChEMBL")], strict=True
):
    data = b[b.panel == name]
    for key, title, ink, m in [
        ("limited", "Range-aware", "#00796b", "o"),
        ("exact", "Assumes exact repeats", "#ba4c24", "s"),
        ("random", "Random expectation", "#66778c", "^"),
    ]:
        ax.plot(data.factor, data[key], marker=m, label=title, lw=1.7, ms=4, color=ink)
    ax.set_xticks([1.25, 1.5, 2, 4], ["1.25", "1.5", "2", "4"])
    ax.set_ylim(0, 0.60)
    ax.tick_params(labelsize=8)
    ax.set_title(
        f"{label}  ·  {data.budget.iloc[0]} repeats",
        loc="left",
        color="#12364c",
        fontsize=11,
        fontweight="bold",
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", alpha=0.2)
    ax.set_xlabel("Range expansion factor", fontsize=9)
axs[0].set_ylabel("Worst-case width removed", fontsize=9)
fig.legend(
    *axs[0].get_legend_handles_labels(),
    ncol=3,
    frameon=False,
    loc="lower center",
    fontsize=9,
)
fig.tight_layout(rect=[0, 0.09, 1, 1])
fig.savefig(out / "range.png", dpi=240, bbox_inches="tight")

t = pd.read_csv(out / "refits.csv")
assert len(t) == 4000
fig, axes = plt.subplots(1, 2, figsize=(8, 3.05), sharex=True, sharey=True)
for ax, (panel, title) in zip(
    axes,
    [("original", "ExpansionRx"), ("novel", "ChEMBL · unseen scaffolds")],
    strict=True,
):
    sub = t[(t.panel == panel) & (t["mode"] == "joint")].copy()
    sub["mid"] = (sub.low + sub.high) / 2
    sub = sub.sort_values("mid")
    ax.axvline(0, color="#23374b", lw=1, ls="--")
    colors = [
        "#00796b" if hi < 0 else "#b45126" if lo > 0 else "#8b99aa"
        for lo, hi in zip(sub.low, sub.high, strict=True)
    ]
    ax.hlines(range(1, len(sub) + 1), sub.low, sub.high, color=colors, lw=0.25)
    ax.set_title(title, fontsize=11, color="#132e47", loc="left", weight="bold")
    ax.set_xticks([-0.06, -0.03, 0, 0.03])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(labelsize=8)
axes[0].set_ylabel("Refits sorted by midpoint", fontsize=9)
fig.supxlabel("MAE difference, L1 minus L2  ·  negative favors L1", fontsize=10)
fig.tight_layout()
fig.savefig(out / "refits.png", dpi=260, bbox_inches="tight")
