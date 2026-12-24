"""Conditional simultaneous bands and allocation of hypothetical exact retests."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from clearance_eval.analysis import METHODS, difference_bounds

root = Path(__file__).resolve().parents[1]
out = root / "results/followup"
out.mkdir(exist_ok=True)
pairs = list(combinations(METHODS, 2))


def matrix(f, mask=False):
    y = f.value.to_numpy()
    k = f.kind.to_numpy()
    if mask:
        assert (k == 0).all()
        a, b = np.quantile(y, [0.2, 0.8])
        edge = y.clip(a, b)
        k = np.sign(y - edge)
    else:
        edge = y
    p = f[METHODS].to_numpy()
    idx = np.array(list(combinations(range(len(METHODS)), 2)))
    u, v = p[:, idx[:, 1]], p[:, idx[:, 0]]
    low, high = difference_bounds(edge[:, None], k[:, None], 0.0, u, v)
    truth = np.abs(y[:, None] - u) - np.abs(y[:, None] - v) if mask else None
    if mask:
        assert (truth >= low - 1e-12).all() and (truth <= high + 1e-12).all()
    return low, high, k, truth, p


def bands(f, panel, by, seed):
    low, high, *_ = matrix(f)
    x = np.hstack([low, high])
    g, ix, n = np.unique(f[by], return_inverse=True, return_counts=True)
    score = np.zeros((len(g), x.shape[1]))
    np.add.at(score, ix, x - x.mean(axis=0))
    score *= np.sqrt(len(g) / (len(g) - 1)) / len(x)
    se = np.linalg.norm(score, axis=0)
    assert (se > 0).all()
    z = score / se
    rng = np.random.default_rng(seed)
    maxima = np.concatenate(
        [np.abs(rng.normal(size=(250, len(g))) @ z).max(axis=1) for _ in range(40)]
    )
    # Split alpha equally across the two scaffold panels, without assuming independence.
    critical = np.quantile(maxima, 0.95 if by != "series" else 0.975, method="higher")
    for j, (ref, cand) in enumerate(pairs):
        l, h = low[:, j].mean(), high[:, j].mean()
        a = l - critical * se[j]
        b = h + critical * se[j + len(pairs)]
        yield {
            "panel": panel,
            "by": by,
            "n_groups": len(g),
            "max_group_share": max(n) / len(x),
            "reference": ref,
            "candidate": cand,
            "low": l,
            "high": h,
            "critical": critical,
            "outer_low": a,
            "outer_high": b,
            "resolved": a > 0 or b < 0,
        }


def budget(f, panel, mask, seed):
    low, high, k, truth, p = matrix(f, mask)
    w = np.maximum(high - low, 0).mean(axis=1)
    w[w < 1e-13] = 0
    ids = np.flatnonzero(k)
    rng = np.random.default_rng(seed)
    assert (w[k == 0] == 0).all()
    width = w.sum()
    assert width > 0
    y = f.value.to_numpy()
    if mask:
        y = y.clip(*np.quantile(y, [0.2, 0.8]))
    projected = np.where(
        k[:, None] < 0, np.minimum(y[:, None], p), np.maximum(y[:, None], p)
    )
    projected[k == 0] = y[k == 0, None]
    idx = np.array(list(combinations(range(p.shape[1]), 2)))
    distance = 2 * np.abs(projected[:, idx[:, 0]] - projected[:, idx[:, 1]])
    np.testing.assert_allclose(distance, high - low, rtol=0, atol=1e-12)
    order = {
        "width": w,
        "spread": np.ptp(p, axis=1),
        "projected_range": np.ptp(projected, axis=1),
    }

    def resolved(t):
        l = low.sum(axis=0) + (truth[t] - low[t]).sum(axis=0)
        h = high.sum(axis=0) + (truth[t] - high[t]).sum(axis=0)
        return int(((l > 1e-10) | (h < -1e-10)).sum())

    for frac in [0.10] if mask else [0.01, 0.05, 0.10, 0.20]:
        b = int(np.ceil(frac * len(ids)))
        common = {
            "panel": panel,
            "masked": mask,
            "fraction": frac,
            "eligible": len(ids),
            "budget": b,
            "informative": int((w > 0).sum()),
            "initial_width": width / len(f),
            "initial_resolved": int(
                ((low.mean(axis=0) > 0) | (high.mean(axis=0) < 0)).sum()
            ),
        }
        for policy, scores in order.items():
            t = ids[np.argsort(-scores[ids], kind="stable")[:b]]
            yield dict(
                **common,
                policy=policy,
                width_removed=w[t].sum() / width,
                resolved=resolved(t) if mask else None,
            )
        if mask:
            choices = [rng.choice(ids, b, replace=False) for _ in range(2000)]
            rates = np.array([w[t].sum() / width for t in choices])
            counts = np.array([resolved(t) for t in choices])
            yield dict(
                **common,
                policy="random_simulated",
                width_removed=rates.mean(),
                resolved=counts.mean(),
                width_p025=np.quantile(rates, 0.025),
                width_p975=np.quantile(rates, 0.975),
                resolved_p025=np.quantile(counts, 0.025),
                resolved_p975=np.quantile(counts, 0.975),
            )
        yield dict(
            **common,
            policy="random_expected",
            width_removed=b / len(ids),
            resolved=None,
        )


if __name__ == "__main__":
    f = pd.read_csv(root / "results/validation/pred.csv")
    panels = {"original": f[f.panel == "original"], "novel": f[f.novel]}
    intervals = []
    retest = []
    for j, (name, frame) in enumerate(panels.items()):
        intervals.extend(bands(frame, name, "series", 763 + j))
        if name == "novel":
            intervals.extend(bands(frame, name, "document_chembl_id", 765))
        retest.extend(budget(frame, name, False, 810 + j))
        retest.extend(budget(frame[frame.kind == 0], name, True, 810 + j))
    a = pd.DataFrame(intervals)
    a.to_csv(out / "bands.csv", index=False)
    b = pd.DataFrame(retest)
    b.to_csv(out / "allocation.csv", index=False)
    print(a.groupby(["panel", "by"]).resolved.sum())
    print(a[a.candidate.eq("exact_l1")].to_string(index=False))
    print(b[b.fraction.eq(0.10)].to_string(index=False))
