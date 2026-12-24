"""Extend the verified bootstrap sequence without modifying the original outputs."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))
from evaluate import bounds
from prepare import out

from clearance_eval.snapshots import load


def main():
    raw, X = load("expansion")
    r = raw[0]
    text = r["HLM CLint"].astype("string").str.strip()
    k = np.select(
        [
            text.str.startswith("<").fillna(False).to_numpy(bool),
            text.str.startswith(">").fillna(False).to_numpy(bool),
        ],
        [-1, 1],
        0,
    )
    x = pd.to_numeric(text.str.lstrip("<> ")).to_numpy(float, na_value=np.nan)
    good = np.isfinite(x) & (x >= 0) & ~((x == 0) & (k < 0))
    train = np.flatnonzero(
        good & r["Molecule Name"].isin(raw[1]["Molecule Name"]).to_numpy()
    )
    held = np.flatnonzero(
        good & r["Molecule Name"].isin(raw[2]["Molecule Name"]).to_numpy()
    )
    y = np.log10(1 + x)
    groups = pd.read_csv(out / "original.csv", keep_default_na=False).series.to_numpy()
    ext = pd.read_csv(out / "external.csv", keep_default_na=False)
    ext["kind"] = ext.kind.astype(int)
    ext["panel"] = "external"
    orig = pd.DataFrame(
        {
            "value": y[held],
            "kind": k[held],
            "series": groups[held],
            "panel": "original",
            "novel": False,
        }
    )
    frame = pd.concat(
        [orig, ext[orig.columns.tolist() + ["document_chembl_id", "assay_chembl_id"]]],
        ignore_index=True,
    )
    allX = np.vstack([X, np.load(out / "external.npy")])
    valid = np.r_[held, np.arange(len(X), len(allX))]
    ids = train[k[train] == 0]
    clusters = [ids[groups[ids] == g] for g in np.unique(groups[ids])]
    print("Training clusters", len(clusters), flush=True)
    testX = allX[valid]

    def run(j):
        seed = 20261224 + j
        rng = np.random.default_rng(seed)
        sample = np.concatenate(
            [clusters[i] for i in rng.integers(len(clusters), size=len(clusters))]
        )
        center = y[sample].mean()
        ds = lgb.Dataset(X[sample], label=y[sample] - center)
        means = []
        for obj in ["regression_l1", "regression"]:
            params = {
                "learning_rate": 0.1,
                "num_leaves": 31,
                "seed": 42,
                "num_threads": 1,
                "verbosity": -1,
                "deterministic": True,
                "force_col_wise": True,
                "objective": obj,
                "feature_fraction": 1.0,
            }
            model = lgb.train(params, ds, num_boost_round=100)
            means.append(np.maximum(0, model.predict(testX, num_threads=1) + center))
        if j % 10 == 0:
            print("refit", j, flush=True)
        return means

    saved = np.load(out / "refits.npy", mmap_mode="r")
    target = out.parent / "followup"
    target.mkdir(exist_ok=True)
    np.testing.assert_allclose(run(0), saved[0], atol=1e-12, rtol=0)

    def summarise(i):
        a, b = saved[i] if i < 100 else run(i)
        lo, hi = bounds(frame.value.to_numpy(), frame.kind.to_numpy(), a, b, "mae")
        rows = []
        for panel, mask in [
            ("original", frame.panel.eq("original")),
            ("novel", frame.novel),
        ]:
            g, ix = np.unique(frame.series[mask], return_inverse=True)
            rng = np.random.default_rng(20271224 + i)
            w = np.bincount(rng.integers(len(g), size=len(g)), minlength=len(g))[ix]
            for mode, wt in [("training", None), ("joint", w)]:
                rows.append(
                    [
                        i,
                        panel,
                        mode,
                        np.average(lo[mask], weights=wt),
                        np.average(hi[mask], weights=wt),
                    ]
                )
        return rows

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = []
        for i, r in enumerate(pool.map(summarise, range(1000))):
            rows.extend(r)
            if (i + 1) % 100 == 0:
                pd.DataFrame(
                    rows, columns=["rep", "panel", "mode", "low", "high"]
                ).to_csv(target / "refits.csv", index=False)


if __name__ == "__main__":
    main()
