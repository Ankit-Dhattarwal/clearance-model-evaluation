"""Prepare a parent-disjoint external clearance panel and chemical series."""

import hashlib
import json
import subprocess

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from useful_rdkit_utils import RDKitDescriptors

from clearance_eval.snapshots import ROOT, load

out = ROOT / "results/validation"
out.mkdir(parents=True, exist_ok=True)
sha = "66c351afcee3acc87bf7f2044ad02f912b18f0c8bd4b79542c17031ea5355f24"
url = "https://raw.githubusercontent.com/eva-mitropoulou/censorADMET/f8a6a5d7f2d03b4030f81feb8f1a6dd3a0a1a807/data/admet_endpoints/Clearance_mLminkg.parquet"


def identity(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None, None
    p = rdMolStandardize.FragmentParent(m)
    Chem.GetSymmSSSR(p)
    k = Chem.MolToInchiKey(p)[:14]
    if not k:
        raise ValueError(s)
    return k, MurckoScaffoldSmiles(mol=p, includeChirality=False) or "acyclic"


def prepare():
    path = ROOT / "data/validation/clearance.parquet"
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        subprocess.run(["curl", "-fsSL", url, "-o", str(path)], check=True)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
    x = pd.read_parquet(path)
    counts = {"input": len(x)}
    s = x.assay_description.fillna("").str.lower()
    keep = (
        s.str.contains("human") & s.str.contains("liver") & s.str.contains("microsom")
        | s.str.contains(r"\bhlms?\b")
    ) & ~s.str.contains(
        r"\b(?:rats?|mice|mouse|dogs?|monkeys?|rabbits?|canine|murine|renal|intestinal)\b|hepatocyte"
    )
    x = x[keep].copy()
    counts["screened"] = len(x)
    print(counts, flush=True)
    raw = load("expansion")[0][0]
    raw["key"], raw["series"] = zip(*map(identity, raw.SMILES))
    assert raw.key.notna().all()
    raw[["key", "series"]].to_csv(out / "original.csv", index=False)
    x["key"], x["series"] = zip(*map(identity, x.standardized_smiles))
    x = x.dropna(subset=["key"]).sort_values("activity_id")
    counts["parsed"] = len(x)
    x = x.drop_duplicates("key")
    counts["unique"] = len(x)
    x = x[~x.key.isin(raw.key)].copy()
    x["novel"] = ~x.series.isin(raw.series) & (x.series != "acyclic")
    counts.update(parent_disjoint=len(x), novel=int(x.novel.sum()))
    print(counts, flush=True)
    x["kind"] = x.standard_relation.str[0].map({"<": -1, ">": 1, "=": 0})
    p = np.where(x.kind == -1, x.lower_bound_p, x.upper_bound_p)
    assert np.isfinite(p).all() and x.kind.notna().all()
    x["value"] = np.log10(1 + 10.0 ** (-p))
    x.to_csv(out / "external.csv", index=False)
    (out / "flow.json").write_text(json.dumps(counts, indent=2))
    calc = RDKitDescriptors()
    X = np.asarray([calc.calc_smiles(s) for s in x.standardized_smiles], dtype=float)
    assert X.shape == (len(x), 217) and not np.isinf(X).any()
    np.save(out / "external.npy", X)


if __name__ == "__main__":
    prepare()
