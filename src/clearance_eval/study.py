"""Generate held-out predictions and chemical-group assignments for each cohort."""
from __future__ import annotations

import argparse
import json
import platform
from importlib.metadata import version

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

from .cluster_baseline import butina_cluster_ids
from .models import predict
from .snapshots import load, output_dir

PUBLIC = ("HLM CLint", "MLM CLint")


def structures(frame):
    mols = [Chem.MolFromSmiles(s) for s in frame.SMILES]
    if any(m is None for m in mols):
        raise ValueError("Unparseable molecule")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp = [generator.GetFingerprint(m) for m in mols]
    parent_keys = []
    fallback_count = 0
    chooser = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
    for mol in mols:
        try:
            key = Chem.MolToInchiKey(rdMolStandardize.FragmentParent(mol))
        except Chem.rdchem.KekulizeException:
            # Some raw structures parse, but normalization changes aromaticity.
            key = Chem.MolToInchiKey(chooser.choose(mol))
            fallback_count += 1
        parent_keys.append(key[:14])
    print("Parent normalization fallbacks", fallback_count, flush=True)
    keys = np.asarray(parent_keys)
    if (keys == "").any():
        raise ValueError("Missing parent key")
    return keys, fp


def similarity(fp, train, held):
    ref = [fp[i] for i in train]
    return np.array([max(DataStructs.BulkTanimotoSimilarity(fp[i], ref)) for i in held])


def aligned(frame, ids):
    if any(d[ids].isna().any() or not d[ids].is_unique for d in frame):
        raise ValueError("Missing or nonunique identifiers")
    raw, train, test = frame
    if set(train[ids]) & set(test[ids]):
        raise ValueError("Overlapping train and test identifiers")
    raw = raw.set_index(ids)
    if not raw.loc[train[ids], "SMILES"].equals(train.set_index(ids).SMILES):
        raise ValueError("Training structures differ")


def public_inputs(frames):
    aligned(frames, "Molecule Name")
    raw, train, test = [d.set_index("Molecule Name") for d in frames]
    membership = np.full(len(raw), "excluded", dtype="U8")
    counts = []
    for label, table in (("train", train), ("test", test)):
        if not raw.loc[table.index, "SMILES"].equals(table.SMILES):
            raise ValueError("Structures differ")
        membership[raw.index.isin(table.index)] = label
        for e in table.columns.drop("SMILES"):
            reports = raw.loc[table.index, e].astype("string").str.strip()
            exact = pd.to_numeric(reports, errors="coerce").to_numpy(float, na_value=np.nan)
            if not np.allclose(exact, table[e].to_numpy(float), equal_nan=True):
                raise ValueError(f"Exact values differ for {e}")
            left = int(reports.str.startswith("<").sum())
            right = int(reports.str.startswith(">").sum())
            n = int(reports.count())
            if n != left + right + np.isfinite(exact).sum():
                raise ValueError(f"Unrecognized modifier for {e}")
            counts.append(dict(endpoint=e, split=label, exact=n-left-right, left=left,
                               right=right, unreported=len(table)-n, fraction=(left+right)/n))
    pd.DataFrame(counts).to_csv(output_dir("expansion") / "coverage.csv", index=False)
    return membership


def public_run(frames, X, keys, fp):
    out = output_dir("expansion")
    raw = frames[0]
    member = public_inputs(frames)
    te = np.flatnonzero(member == "test")
    shared = np.isin(keys, keys[te]) & (member == "train")
    groups = np.full(len(raw), -1)
    groups[te] = butina_cluster_ids(raw.SMILES.iloc[te].tolist())
    pd.DataFrame(dict(row=np.arange(len(raw)), split=member, group=groups,
                      shared_train=shared)).to_csv(out / "partitions.csv", index=False)
    print("Shared training parent rows", shared.sum(), flush=True)
    rows = []
    for e in PUBLIC:
        text = raw[e].astype("string").str.strip()
        k = np.select([text.str.startswith("<").fillna(False).to_numpy(bool),
                       text.str.startswith(">").fillna(False).to_numpy(bool)], [-1, 1], 0)
        x = pd.to_numeric(text.str.lstrip("<> ")).to_numpy(float, na_value=np.nan)
        good = np.isfinite(x) & (x >= 0) & ~((x == 0) & (k < 0))
        print(e, "excluded contradictory reports by split", pd.Series(member[~good & text.notna().to_numpy()]).value_counts().to_dict())
        held = np.flatnonzero((member == "test") & good)
        for design, shift in (("official", 1.0), ("offset01", 0.1), ("parent_excluded", 1.0)):
            use = (member == "train") & good
            if design == "parent_excluded":
                use &= ~shared
            fit = np.flatnonzero(use)
            y = np.log10(shift + x)
            z = predict(X, y, k, fit, held)
            frame = pd.DataFrame(dict(design=design, row=held, endpoint=e, group=groups[held],
                                      fold=0, kind=k[held], value=y[held], floor=np.log10(shift),
                                      n_fit=len(fit), n_fit_bound=int((k[fit] != 0).sum()),
                                      similarity=similarity(fp, fit[k[fit] == 0], held)))
            for method, pred in z.items():
                frame[method] = np.maximum(pred, np.log10(shift))
            rows.append(frame)
            print(design, e, len(fit), len(held), flush=True)
    return pd.concat(rows, ignore_index=True)


def main(study):
    frames, X = load(study)
    keys, fp = structures(frames[0])
    out = output_dir(study)
    versions = {p: version(p) for p in ["numpy", "scipy", "pandas", "lightgbm",
                                        "scikit-learn", "useful-rdkit-utils", "rdkit"]}
    versions["python"] = platform.python_version()
    (out / "versions.json").write_text(json.dumps(versions, indent=2) + "\n")
    results = public_run(frames, X, keys, fp)
    if results.duplicated(["design", "endpoint", "row"]).any():
        raise ValueError("Duplicate held-out prediction")
    results.to_csv(out / "predictions.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=["expansion"])
    main(parser.parse_args().study)
