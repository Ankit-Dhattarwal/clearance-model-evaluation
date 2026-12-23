"""Prepare separate, revision-pinned datasets locally. No submission API."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from useful_rdkit_utils import RDKitDescriptors

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    "expansion": ("openadmet-expansionrx-challenge-data", "6b898ccc43d10d25b230fb09e22a6e30c30022b5",
                  "expansion_data_", ("raw", "train", "test")),
}


def data_dir(study: str) -> Path:
    return ROOT / "data" / study / SOURCES[study][1]


def output_dir(study: str) -> Path:
    return ROOT / "results" / study


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(study: str) -> None:
    repo, revision, prefix, parts = SOURCES[study]
    folder = data_dir(study)
    folder.mkdir(parents=True, exist_ok=True)
    out = output_dir(study)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for part in parts:
        name = prefix + part + ".csv"
        target = folder / name
        if not target.exists():
            url = f"https://huggingface.co/datasets/openadmet/{repo}/resolve/{revision}/{name}"
            tmp = target.with_suffix(".partial")
            subprocess.run(["curl", "-fsSL", "--retry", "2", "--max-time", "60", url,
                            "--output", str(tmp)], check=True)
            pd.read_csv(tmp, usecols=["SMILES"])
            tmp.replace(target)
        manifest[name] = digest(target)
    if manifest != json.loads((ROOT / "evidence/inputs.json").read_text()):
        raise ValueError("Unexpected ExpansionRx file hashes")
    (out / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")
    raw_path = folder / (prefix + parts[0] + ".csv")
    raw = pd.read_csv(raw_path)
    if raw.SMILES.isna().any():
        raise ValueError("Missing molecular structures")
    calc = RDKitDescriptors()
    print(f"{study} generating descriptors for {len(raw)} structures", flush=True)
    X = np.asarray([calc.calc_smiles(s) for s in raw.SMILES], dtype=float)
    if X.ndim != 2 or np.isinf(X).any() or np.isnan(X).all(axis=1).any():
        raise ValueError("Invalid descriptor matrix")
    np.savez_compressed(out / "features.npz", X=X, source=digest(raw_path))
    print(f"{study} {X.shape}, {np.isnan(X).sum()} missing descriptor entries", flush=True)


def load(study: str) -> tuple[list[pd.DataFrame], np.ndarray]:
    _, _, prefix, parts = SOURCES[study]
    paths = [data_dir(study) / (prefix + part + ".csv") for part in parts]
    out = output_dir(study)
    if {p.name: digest(p) for p in paths} != json.loads((out / "inputs.json").read_text()):
        raise ValueError("Source snapshot changed. Regenerate descriptors.")
    frames = [pd.read_csv(p) for p in paths]
    with np.load(out / "features.npz") as bundle:
        if bundle["source"].item() != digest(paths[0]) or len(bundle["X"]) != len(frames[0]):
            raise ValueError("Descriptor cache does not match the source file")
        return frames, bundle["X"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=SOURCES)
    prepare(parser.parse_args().study)
