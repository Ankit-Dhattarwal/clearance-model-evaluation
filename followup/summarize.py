"""Summarize paired refits. Wilson limits quantify simulation error only."""

from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
out = root / "results/followup"
t = pd.read_csv(out / "refits.csv")
assert len(t) == 4000 and not t.duplicated(["rep", "panel", "mode"]).any()
old = pd.read_csv(root / "validation/tables/repetitions.csv")


def sort(f):
    return f.set_index(["panel", "mode", "rep"])[["low", "high"]].sort_index()


pd.testing.assert_frame_equal(
    sort(t[t.rep < 100]), sort(old[old["mode"] != "seed"]), atol=1e-12, rtol=0
)
rows = []
for (panel, mode), g in t.groupby(["panel", "mode"]):
    n = len(g)
    assert set(g.rep) == set(range(1000)) and (g.low <= g.high).all()
    neg = (g.high < 0).sum()
    pos = (g.low > 0).sum()
    p = neg / n
    z = 1.95996398454
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    rows.append(
        {
            "panel": panel,
            "mode": mode,
            "l1": neg,
            "l2": pos,
            "unresolved": n - neg - pos,
            "outer_low": g.low.quantile(0.025),
            "outer_high": g.high.quantile(0.975),
            "mc_low": center - half,
            "mc_high": center + half,
        }
    )
a = pd.DataFrame(rows)
a.to_csv(out / "summary.csv", index=False)
print(a.to_string(index=False))
