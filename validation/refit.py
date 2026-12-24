"""Replay the original eight fits and refit the primary contrast with scaffold bootstrap."""

from concurrent.futures import ThreadPoolExecutor

import lightgbm as lgb
import numpy as np
import pandas as pd
from prepare import out

from clearance_eval.models import predict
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
    preds = predict(allX, y, k, train, valid)
    archive = pd.read_csv(out.parent / "expansion/predictions.csv").query(
        "design=='official' and endpoint=='HLM CLint'"
    )
    assert np.array_equal(held, archive.row)
    for key, v in preds.items():
        frame[key] = np.maximum(0, v)
        np.testing.assert_allclose(
            frame[key][: len(held)], archive[key], atol=1e-10, rtol=0
        )
    frame.to_csv(out / "pred.csv", index=False)
    print("Replayed all eight models", len(frame), flush=True)
    ids = train[k[train] == 0]
    clusters = [ids[groups[ids] == g] for g in np.unique(groups[ids])]
    print("Training clusters", len(clusters), flush=True)
    testX = allX[valid]

    def run(j):
        seed = 20261224 + j
        boot = j < 100
        rng = np.random.default_rng(seed)
        sample = (
            np.concatenate(
                [clusters[i] for i in rng.integers(len(clusters), size=len(clusters))]
            )
            if boot
            else ids
        )
        center = y[sample].mean()
        ds = lgb.Dataset(X[sample], label=y[sample] - center)
        means = []
        for obj in ["regression_l1", "regression"]:
            params = {
                "learning_rate": 0.1,
                "num_leaves": 31,
                "seed": 42 if boot else seed,
                "num_threads": 1,
                "verbosity": -1,
                "deterministic": True,
                "force_col_wise": True,
                "objective": obj,
                "feature_fraction": 1.0 if boot else 0.8,
            }
            model = lgb.train(params, ds, num_boost_round=100)
            means.append(np.maximum(0, model.predict(testX, num_threads=1) + center))
        if j % 10 == 0:
            print("refit", j, flush=True)
        return means

    with ThreadPoolExecutor(max_workers=4) as pool:
        refits = np.asarray(list(pool.map(run, range(110))))
    np.save(out / "refits.npy", refits)


if __name__ == "__main__":
    main()
