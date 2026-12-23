"""Cluster test molecules by Morgan fingerprint similarity."""
from collections.abc import Sequence

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator


def butina_cluster_ids(smiles: Sequence[str], threshold: float = 0.35) -> np.ndarray:
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("Tanimoto threshold must be finite and between 0 and 1")
    if not smiles:
        return np.empty(0, dtype=np.int32)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    molecules = [Chem.MolFromSmiles(value) for value in smiles]
    invalid = [index for index, molecule in enumerate(molecules) if molecule is None]
    if invalid:
        raise ValueError(f"Invalid SMILES at row indices: {invalid[:10]}")
    fps = [generator.GetFingerprint(molecule) for molecule in molecules]
    # Keep only threshold-neighbour edges instead of RDKit's dense n-by-n
    # distance matrix. This matters because the standard condensed input is
    # expanded to a dense matrix internally by RDKit Butina.
    neighbors = [[i] for i in range(len(fps))]
    for i in range(1, len(fps)):
        similarities = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        for j, similarity in enumerate(similarities):
            if similarity >= threshold:
                neighbors[i].append(j)
                neighbors[j].append(i)
        if i % 1000 == 0:
            print(f"Computed pairwise fingerprints for {i:,}/{len(fps):,}", flush=True)
    for row in neighbors:
        row.sort()

    # Reproduce RDKit Butina's center-priority / reordering procedure on the
    # sparse threshold graph. Neighbours include the point itself, as RDKit's
    # distance matrix does (self-similarity is one).
    sorted_indices = sorted(((len(row), i) for i, row in enumerate(neighbors)), reverse=True)
    seen = np.zeros(len(fps), dtype=bool)
    clusters: list[tuple[int, ...]] = []
    while sorted_indices and sorted_indices[0][0] > 1:
        _, idx = sorted_indices.pop(0)
        if seen[idx]:
            continue
        cluster = [idx]
        seen[idx] = True
        for neighbor in neighbors[idx]:
            if not seen[neighbor]:
                cluster.append(neighbor)
                seen[neighbor] = True
        clusters.append(tuple(cluster))
        affected = {neighbor for point in cluster for neighbor in neighbors[point] if not seen[neighbor]}
        for pos, (_, point) in enumerate(sorted_indices):
            if point in affected:
                neighbors[point] = [neighbor for neighbor in neighbors[point] if not seen[neighbor]]
                sorted_indices[pos] = (len(neighbors[point]), point)
        sorted_indices.sort(reverse=True)
    while sorted_indices:
        _, idx = sorted_indices.pop(0)
        if not seen[idx]:
            clusters.append((idx,))
            seen[idx] = True
    cluster_ids = np.empty(len(fps), dtype=np.int32)
    for cid, members in enumerate(clusters):
        cluster_ids[list(members)] = cid
    print(
        f"Butina clusters: {len(clusters):,}; "
        f"largest cluster: {max(map(len, clusters)):,}; "
        f"singletons: {sum(len(c) == 1 for c in clusters):,}",
        flush=True,
    )
    return cluster_ids
