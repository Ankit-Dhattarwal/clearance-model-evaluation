"""Exploratory checks after the primary analysis, using public predictions alone."""
import numpy as np
import pandas as pd

from .analysis import METHODS, contrasts, resample
from .cluster_baseline import butina_cluster_ids
from .snapshots import load, output_dir


def main():
    out = output_dir("expansion")
    df = pd.read_csv(out / "predictions.csv")
    methods = [m for m in METHODS if m in df]
    (raw, _, test), _ = load("expansion")
    frame = df[df.design == "official"].copy()
    idx = np.flatnonzero(raw["Molecule Name"].isin(test["Molecule Name"]))
    reports = []
    for threshold in [0.5, 0.7]:
        labels = butina_cluster_ids(raw.SMILES.iloc[idx].tolist(), threshold)
        alt = frame.copy()
        alt["group"] = alt.row.map(dict(zip(idx, labels, strict=True)))
        if alt.group.isna().any():
            raise ValueError("Missing cluster assignments")
        for record in resample(alt, methods):
            group = alt[alt.endpoint == record["endpoint"]].group
            reports.append(dict(threshold=threshold, groups=group.nunique(),
                                largest=group.value_counts(normalize=True).max(), **record))
    pd.DataFrame(reports).to_csv(out / "cluster_sensitivity.csv", index=False)
    results = []
    for fit_name, offset in [("official", 1.), ("offset01", .1)]:
        for score in [1., .1]:
            view = df[df.design == fit_name].copy()
            if score != offset:
                for key in [*methods, "value"]:
                    view[key] = np.log10(np.maximum(10**view[key] - offset, 0.) + score)
                view["floor"] = np.log10(score)
            for endpoint, subset in view.groupby("endpoint"):
                for row in contrasts(subset, methods, exhaustive=True):
                    if row["low"] <= 0 <= row["high"]:
                        status = "unresolved"
                    elif row["exact_delta"] * row["low"] < 0:
                        status = "reversed"
                    elif row["exact_delta"] == 0:
                        status = "exact tie"
                    else:
                        status = "preserved"
                    results.append(dict(endpoint=endpoint, fit=offset, score=score,
                                        status=status, **row))
    results = pd.DataFrame(results)
    results.to_csv(out / "crossed_scales.csv", index=False)
    print(results.groupby(["endpoint", "fit", "score", "status"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
