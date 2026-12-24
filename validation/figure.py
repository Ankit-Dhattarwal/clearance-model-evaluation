"""Display each joint scaffold resample with its own identification interval."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from prepare import out

df = pd.read_csv(out / "repetitions.csv")
fig, axes = plt.subplots(1, 2, figsize=(8, 3.05), sharex=True, sharey=True)
for ax, (panel, title) in zip(
    axes,
    [("original", "ExpansionRx"), ("novel", "ChEMBL · unseen scaffolds")],
    strict=True,
):
    sub = df[(df.panel == panel) & (df["mode"] == "joint")].copy()
    sub["mid"] = (sub.low + sub.high) / 2
    sub = sub.sort_values("mid")
    ax.axvline(0, color="#23374b", lw=1, ls="--")
    colors = [
        "#00796b" if hi < 0 else "#b45126" if lo > 0 else "#8b99aa"
        for lo, hi in zip(sub.low, sub.high, strict=True)
    ]
    ax.hlines(range(1, len(sub) + 1), sub.low, sub.high, color=colors, lw=1)
    ax.set_title(title, fontsize=11, color="#132e47", loc="left", weight="bold")
    ax.set_xticks([-0.06, -0.03, 0, 0.03])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(labelsize=8)
axes[0].set_ylabel("Refits sorted by midpoint", fontsize=9)
fig.supxlabel("MAE difference, L1 minus L2  ·  negative favors L1", fontsize=10)
fig.tight_layout()
fig.savefig(out / "refits.png", dpi=260, bbox_inches="tight")
