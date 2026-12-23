"""Exploratory one-sided squared-error objective for inequality labels.

This implements the established CensoredMSE idea for a LightGBM pilot. It is
not a new loss and is not the Tobit or CensorADMET objective.
"""

from __future__ import annotations

from collections.abc import Callable

import lightgbm as lgb
import numpy as np


def make_one_sided_squared_error_objective(
    censor_type: np.ndarray,
) -> Callable[[np.ndarray, lgb.Dataset], tuple[np.ndarray, np.ndarray]]:
    """Create an objective for exact/left-/right-censored labels.

    `censor_type` must align with the rows in the LightGBM training dataset:
    0 = exact, 1 = left-censored (true value <= reported bound),
    2 = right-censored (true value >= reported bound).
    """
    types = np.asarray(censor_type, dtype=np.int8)
    if types.ndim != 1 or not np.isin(types, [0, 1, 2]).all():
        raise ValueError("censor_type must be a vector containing only 0, 1, or 2")

    def objective(prediction: np.ndarray, dataset: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
        target = dataset.get_label()
        if target.shape != types.shape:
            raise ValueError("censor_type must align with the LightGBM dataset rows")

        error = prediction - target
        exact = types == 0
        left_violation = (types == 1) & (error > 0)
        right_violation = (types == 2) & (error < 0)
        active = exact | left_violation | right_violation

        gradient = np.zeros_like(prediction)
        hessian = np.full_like(prediction, 1e-6)
        gradient[active] = 2.0 * error[active]
        hessian[active] = 2.0
        return gradient, hessian

    return objective
