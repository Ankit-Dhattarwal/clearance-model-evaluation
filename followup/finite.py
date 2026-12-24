"""Worst-case width reduction if a measurement can remain censored."""

from itertools import combinations

import numpy as np
import pandas as pd
from check import METHODS, matrix, out, root

from clearance_eval.analysis import difference_bounds

df = pd.read_csv(root / "results/validation/pred.csv")
rows = []
for name, frame in [("original", df[df.panel == "original"]), ("novel", df[df.novel])]:
    lo, hi, k, _, p = matrix(frame)
    w = (hi - lo).mean(axis=1)
    i, j = np.array(list(combinations(range(len(METHODS)), 2))).T
    idx = np.flatnonzero(k)
    b = int(np.ceil(0.1 * len(idx)))
    for r in [1.25, 1.5, 2.0, 4.0]:
        y = np.log10(1 + (10.0 ** frame.value.to_numpy() - 1) * np.power(r, k))
        l, h = difference_bounds(y[:, None], k[:, None], 0, p[:, j], p[:, i])
        assert ((h - l) <= (hi - lo) + 1e-12).all()
        gain = np.maximum(w - (h - l).mean(axis=1), 0)
        scores = {"limited": gain, "exact": w, "spread": np.ptp(p, axis=1)}
        record = {
            "panel": name,
            "factor": r,
            "budget": b,
            "random": b / len(idx) * gain.sum() / w.sum(),
        }
        for policy, score in scores.items():
            pick = idx[np.argsort(-score[idx], kind="stable")[:b]]
            record[policy] = gain[pick].sum() / w.sum()
        assert record["limited"] + 1e-12 >= max(
            record["exact"], record["spread"], record["random"]
        )
        rows.append(record)
tab = pd.DataFrame(rows)
tab.to_csv(out / "limited.csv", index=False)
print(tab.to_string(index=False))
