"""Secondary metric for exact assay reports."""

from __future__ import annotations

import numpy as np


def rae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Relative absolute error against a mean-prediction baseline."""
    truth = np.asarray(y_true, dtype=float)
    prediction = np.asarray(y_pred, dtype=float)
    if truth.ndim != 1 or prediction.shape != truth.shape or truth.size == 0:
        raise ValueError("y_true and y_pred must be non-empty one-dimensional arrays of equal shape")
    denominator = np.abs(truth - truth.mean()).sum()
    if denominator == 0:
        raise ValueError("RAE is undefined when all validation targets are equal")
    return float(np.abs(truth - prediction).sum() / denominator)
