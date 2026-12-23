"""Compare fixed predictions on exact records and on partly observed outcomes."""
from __future__ import annotations

import argparse
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .metrics import rae
from .models import BASE, TOBIT
from .snapshots import output_dir

N_BOOT = 2000
METHODS = [BASE, "exact_l1", "extra_trees", "substitute", "one_sided", *TOBIT]


def difference_bounds(y, kind, floor, a, b):
    """Sharp per-record bounds on absolute error of a minus that of b.

    Both predictors must be evaluated at the same unknown assay value.
    Bounds use the closure of each strict inequality. No cross-row restrictions.
    """
    edge = np.abs(y - a) - np.abs(y - b)
    left = np.where(np.isfinite(floor), floor, np.minimum(a, b))
    far = np.where(kind < 0, np.abs(left - a) - np.abs(left - b),
                   np.where(kind > 0, b - a, edge))
    return np.minimum(edge, far), np.maximum(edge, far)


def score_exact(frame, methods):
    e = frame[frame.kind == 0]
    y = e.value.to_numpy()
    for name in methods:
        a = e[name].to_numpy()
        yield dict(method=name, n=len(y), rae=rae(y, a), mae=np.abs(a-y).mean(),
                   r2=1-np.sum((a-y)**2)/np.sum((y-y.mean())**2),
                   spearman=spearmanr(a, y).statistic)


def bound_summary(frame, methods):
    for direction in [-1, 1]:
        x = frame[frame.kind == direction]
        if x.empty:
            continue
        for method in methods:
            distance = np.maximum(direction * (x.value - x[method]), 0)
            yield dict(method=method, direction=direction, n=len(x),
                       outside=(distance > 0).mean(), distance=distance.mean())


def contrasts(frame, methods, exhaustive=False):
    y, k, floor = [frame[name].to_numpy() for name in ["value", "kind", "floor"]]
    exact = k == 0
    groups, ids, sizes = np.unique(frame.group, return_inverse=True, return_counts=True)
    pairs = list(combinations(methods, 2)) if exhaustive else [(BASE, m) for m in methods[1:]]
    for reference, candidate in pairs:
        a, b = frame[candidate].to_numpy(), frame[reference].to_numpy()
        lo, hi = difference_bounds(y, k, floor, a, b)
        grouped = np.column_stack([np.bincount(ids, weights=v) for v in (lo, hi)])
        equal = (grouped / sizes[:, None]).mean(axis=0)
        leave = (grouped.sum(axis=0) - grouped) / (len(y) - sizes[:, None])
        yield dict(method=candidate, reference=reference, n=len(y), groups=len(groups),
                   max_share=sizes.max()/len(y), exact_delta=lo[exact].mean(),
                   low=lo.mean(), high=hi.mean(), fixed_rows=int(np.isclose(lo, hi, atol=1e-12, rtol=0).sum()),
                   equal_low=equal[0], equal_high=equal[1],
                   drop_low=leave[:, 0].min(), drop_high=leave[:, 1].max())


def resample(frame, methods):
    """Resample whole groups jointly across endpoints. Recompute each RAE denominator."""
    groups = np.unique(frame.group)
    rng = np.random.default_rng(20261223)
    boot = rng.multinomial(len(groups), np.full(len(groups), 1/len(groups)), size=N_BOOT)
    scores, bands = [], []
    for endpoint, data in frame.groupby("endpoint"):
        idx = np.searchsorted(groups, data.group)
        y, k, floor = [data[key].to_numpy() for key in ["value", "kind", "floor"]]
        mask = k == 0
        y0 = y[mask]
        pred = data[methods].to_numpy()
        losses = np.abs(pred[mask] - y0[:, None])
        bounds = np.column_stack([v for col in range(len(methods))
                                  for v in difference_bounds(y, k, floor, pred[:, col], pred[:, 0])])
        ratio, mae, identified = [], [], []
        for start in range(0, N_BOOT, 64):
            w = boot[start:start+64, idx].astype(float)
            ew = w[:, mask]
            n = ew.sum(axis=1, keepdims=True)
            with np.errstate(invalid="ignore", divide="ignore"):
                center = ew @ y0[:, None] / n
                denom = (ew * np.abs(y0 - center)).sum(axis=1, keepdims=True)
                ratio.append(ew @ losses / denom)
                mae.append(ew @ losses / n)
                identified.append(w @ bounds / w.sum(axis=1, keepdims=True))
        r, m, z = [np.vstack(arr) for arr in (ratio, mae, identified)]
        scores.append(r)
        for j, name in enumerate(methods):
            bands.append(intervals(endpoint, name, delta_rae=r[:, j]-r[:, 0],
                                   delta_mae=m[:, j]-m[:, 0], low=z[:, j*2], high=z[:, j*2+1]))
    if len(scores) == 4:
        macro = np.mean(scores, axis=0)
        for j, name in enumerate(methods):
            bands.append(intervals("macro", name, delta_rae=macro[:, j]-macro[:, 0]))
    return bands


def intervals(endpoint, method, **arrays):
    result = dict(endpoint=endpoint, method=method)
    for key, a in arrays.items():
        ok = a[np.isfinite(a)]
        if len(ok) < N_BOOT * .95:
            raise ValueError("Too many non-estimable draws")
        result[key+"_n"] = len(ok)
        result[key+"_p025"], result[key+"_p975"] = np.quantile(ok, [.025, .975])
    return result


def analyze(study):
    folder = output_dir(study)
    data = pd.read_csv(folder / "predictions.csv")
    methods = [m for m in METHODS if m in data]
    if not np.isfinite(data[methods + ["value"]].to_numpy()).all():
        raise ValueError("Missing or invalid prediction/measurement")
    primary = "official"
    records = {"exact": [], "limits": [], "ranges": [], "similarity": []}
    for (design, endpoint), f in data.groupby(["design", "endpoint"]):
        common = dict(design=design, endpoint=endpoint)
        for table, gen in [("exact", score_exact(f, methods)), ("limits", bound_summary(f, methods)),
                           ("ranges", contrasts(f, methods, exhaustive=True))]:
            records[table].extend([{**common, **v} for v in gen])
        if design == primary:
            strata = pd.cut(f.similarity, [-np.inf, 0.35, 0.60, np.inf],
                            labels=["distant", "middle", "close"], right=False)
            for name, sub in f.groupby(strata, observed=True):
                x = sub[sub.kind == 0]
                if x.empty:
                    continue
                for method in methods:
                    records["similarity"].append(dict(**common, method=method, band=name, n=len(x),
                                                       mae=np.abs(x.value - x[method]).mean()))
    for table, rows in records.items():
        pd.DataFrame(rows).to_csv(folder / f"{table}.csv", index=False)
    bands = resample(data[data.design == primary], methods)
    pd.DataFrame(bands).to_csv(folder / "resampling.csv", index=False)
    contrasts_table = pd.DataFrame(records["ranges"])
    print(contrasts_table.query("design=='official' and reference=='exact_l2'").round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=["expansion"])
    analyze(parser.parse_args().study)
