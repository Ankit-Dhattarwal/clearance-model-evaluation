"""Paired convex loss bounds, controlled masking and refitting summaries."""

import functools
import operator
from itertools import combinations

import numpy as np
import pandas as pd
from prepare import out

from clearance_eval.analysis import METHODS, difference_bounds


def absolute(t):
    return np.abs(t)


def huber(t):
    v = np.abs(t)
    return 0.5 * np.minimum(v, 0.3) ** 2 + 0.3 * np.maximum(v - 0.3, 0)


def pin(q):
    return lambda t: np.maximum(q * t, (q - 1) * t)


losses = {
    "mae": (absolute, 1.0),
    "huber": (huber, 0.3),
    "pin25": (pin(0.25), 0.25),
    "pin75": (pin(0.75), 0.75),
}


def bounds(y, k, a, b, metric):
    fn, slope = losses[metric]
    edge = fn(y - a) - fn(y - b)
    other = np.where(k < 0, fn(-a) - fn(-b), np.where(k > 0, slope * (b - a), edge))
    return np.minimum(edge, other), np.maximum(edge, other)


def status(d, l, h):
    if l <= 0 <= h:
        return "unresolved"
    if d == 0:
        return "tied"
    return "preserved" if d * l > 0 else "reversed"


def weighted(l, h, g):
    _, ix, n = np.unique(g, return_inverse=True, return_counts=True)
    return [(np.bincount(ix, weights=a) / n).mean() for a in [l, h]]


def score(name, f):
    y, k = f.value.to_numpy(), f.kind.to_numpy()
    exact = k == 0
    doc = f.document_chembl_id.fillna("NA").to_numpy()
    group = f.series.to_numpy()
    rows = []
    left, right = np.quantile(y[exact], [0.2, 0.8])
    true_y = y[exact]
    clipped = np.clip(true_y, left, right)
    mask = np.sign(true_y - clipped)
    for ref, cand in combinations(METHODS, 2):
        a, b = f[cand].to_numpy(), f[ref].to_numpy()
        for key, (fn, _) in losses.items():
            l, h = bounds(y, k, a, b, key)
            if key == "mae":
                np.testing.assert_allclose(
                    [l, h], difference_bounds(y, k, 0.0, a, b), atol=1e-12
                )
            d = l[exact].mean()
            L, H = l.mean(), h.mean()
            ml, mh = bounds(clipped, mask, a[exact], b[exact], key)
            truth = fn(true_y - a[exact]) - fn(true_y - b[exact])
            error = max(0.0, (ml - truth).max(), (truth - mh).max())
            if error > 1e-11:
                raise ValueError(error)
            el, eh = weighted(l, h, group)
            dl, dh = weighted(l, h, doc) if name != "original" else (np.nan, np.nan)
            rows.append(
                {
                    "panel": name,
                    "n": len(y),
                    "exact_n": exact.sum(),
                    "scaffolds": len(set(group)),
                    "metric": key,
                    "candidate": cand,
                    "reference": ref,
                    "exact": d,
                    "low": L,
                    "high": H,
                    "status": status(d, L, H),
                    "equal_low": el,
                    "equal_high": eh,
                    "document_low": dl,
                    "document_high": dh,
                    "masked_n": (mask != 0).sum(),
                    "mask_low": ml.mean(),
                    "mask_high": mh.mean(),
                    "mask_resolved": ml.mean() > 0 or mh.mean() < 0,
                    "max_violation": error,
                }
            )
    return rows


def resampling(name, f, fit):
    y, k = f.value.to_numpy(), f.kind.to_numpy()
    groups, ix = np.unique(f.series, return_inverse=True)
    fitted = fit[:, :, f.index.to_numpy()]
    rows = []
    for i, (a, b) in enumerate(fitted):
        l, h = bounds(y, k, a, b, "mae")
        modes = ["training", "joint"] if i < 100 else ["seed"]
        for mode in modes:
            if mode == "joint":
                rng = np.random.default_rng(20271224 + i)
                w = np.bincount(
                    rng.integers(len(groups), size=len(groups)), minlength=len(groups)
                )[ix]
            else:
                w = np.ones(len(y))
            rows.append(
                {
                    "panel": name,
                    "mode": mode,
                    "rep": i,
                    "exact": np.average(l[k == 0], weights=w[k == 0]),
                    "low": np.average(l, weights=w),
                    "high": np.average(h, weights=w),
                }
            )
    return rows


def main():
    f = pd.read_csv(out / "pred.csv")
    external = f.panel == "external"
    s = pd.read_csv(out / "external.csv").assay_description.str.strip().str.lower()
    narrow = external.copy()
    narrow.loc[external] = s.eq(
        "intrinsic clearance in human liver microsomes"
    ).to_numpy()
    panels = {
        "original": f[~external],
        "novel": f[external & f.novel],
        "parent": f[external],
        "narrow": f[narrow & f.novel],
    }
    results = pd.DataFrame(
        functools.reduce(operator.iadd, (score(n, z) for n, z in panels.items()), [])
    )
    results.to_csv(out / "bounds.csv", index=False)
    print(results.groupby(["panel", "metric", "status"]).size().unstack(fill_value=0))
    print(
        results.query(
            "candidate=='exact_l1' and reference=='exact_l2' and metric=='mae'"
        ).T
    )
    fit = np.load(out / "refits.npy")
    assert fit.shape == (110, 2, len(f)) and np.isfinite(fit).all()
    reps = pd.DataFrame(
        functools.reduce(
            operator.iadd,
            (
                resampling(n, z, fit)
                for n, z in panels.items()
                if n in ["original", "novel"]
            ),
            [],
        )
    )
    reps.to_csv(out / "repetitions.csv", index=False)
    rows = []
    for (panel, mode), t in reps.groupby(["panel", "mode"]):
        rows.append(
            {
                "panel": panel,
                "mode": mode,
                "n": len(t),
                "negative": sum(t.high < 0),
                "positive": sum(t.low > 0),
                "unresolved": sum((t.low <= 0) & (t.high >= 0)),
                "median_low": t.low.median(),
                "median_high": t.high.median(),
                "lower": t.low.quantile(0.025),
                "upper": t.high.quantile(0.975),
                "min_low": t.low.min(),
                "max_high": t.high.max(),
            }
        )
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "uncertainty.csv", index=False)
    print(tab.to_string(index=False))


if __name__ == "__main__":
    main()
