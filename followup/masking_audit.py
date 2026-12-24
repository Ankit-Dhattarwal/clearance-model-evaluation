"""Post hoc comparison on artificially masked, originally exact human reports."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from clearance_eval.analysis import METHODS

root = Path("results/validation")
df = pd.read_csv(root / "pred.csv")
rows = []
for panel, subset in (("original", df.panel.eq("original")), ("novel", df.novel)):
    f = df[subset & df.kind.eq(0)]
    y = f.value.to_numpy()
    low, high = np.quantile(y, [0.2, 0.8])
    clipped = np.clip(y, low, high)
    keep = y == clipped
    for ref, cand in combinations(METHODS, 2):
        a, b = f[cand].to_numpy(), f[ref].to_numpy()
        truth = np.abs(y - a) - np.abs(y - b)
        threshold = np.abs(clipped - a) - np.abs(clipped - b)
        far = np.where(y < low, a - b, np.where(y > high, b - a, threshold))
        l = np.minimum(far, threshold).mean()
        h = np.maximum(far, threshold).mean()
        assert l - 1e-12 <= truth.mean() <= h + 1e-12
        rows.append(
            {
                "panel": panel,
                "candidate": cand,
                "reference": ref,
                "truth": truth.mean(),
                "drop": truth[keep].mean(),
                "substitute": threshold.mean(),
                "lower": l,
                "upper": h,
                "paired": l if l > 0 else min(0, h),
            }
        )
table = pd.DataFrame(rows)
table.to_csv(root / "masking_audit.csv", index=False)
for name, t in table.groupby("panel"):
    for rule in ["drop", "substitute", "paired"]:
        print(
            name,
            rule,
            "ordered",
            sum(t[rule] != 0),
            "opposite",
            sum(t[rule] * t.truth < 0),
        )
