from __future__ import annotations

import math

import numpy as np

from .metrics import *  # noqa: F401,F403
from .metrics import _as_arrays


def calibration_intercept_slope(
    labels: np.ndarray | list[int],
    probabilities: np.ndarray | list[float],
    *,
    max_iterations: int = 100,
    tolerance: float = 1e-8,
) -> dict:
    """Return a JSON-safe calibration assessment with failure status.

    Unpenalized logistic calibration is not estimable under single-class
    outcomes, a constant prediction scale, rank deficiency, or separation.
    Those cases are represented explicitly instead of returning misleading
    very large finite coefficients.
    """

    def unavailable(reason: str, iterations: int = 0) -> dict:
        return {
            "status": "not_estimable",
            "intercept": None,
            "slope": None,
            "reason": reason,
            "iterations": int(iterations),
        }

    try:
        y, p = _as_arrays(labels, probabilities)
    except (TypeError, ValueError) as error:
        return unavailable(str(error))
    if len(np.unique(y)) != 2:
        return unavailable("both outcome classes are required")
    x = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    if not np.all(np.isfinite(x)) or float(np.ptp(x)) < 1e-10:
        return unavailable("prediction logit scale has no usable variation")
    design = np.column_stack([np.ones(len(x)), x])
    if np.linalg.matrix_rank(design) < 2:
        return unavailable("calibration design matrix is rank deficient")

    beta = np.asarray([0.0, 1.0], dtype=np.float64)
    converged = False
    information = np.zeros((2, 2), dtype=np.float64)
    for iteration in range(1, max_iterations + 1):
        eta = np.clip(design @ beta, -30, 30)
        mu = 1.0 / (1.0 + np.exp(-eta))
        weights = mu * (1 - mu)
        information = design.T @ (weights[:, None] * design)
        try:
            condition = float(np.linalg.cond(information))
            if not math.isfinite(condition) or condition > 1e12:
                return unavailable(
                    "singular information matrix (possible separation)",
                    iteration,
                )
            step = np.linalg.solve(information, design.T @ (y - mu))
        except np.linalg.LinAlgError:
            return unavailable(
                "singular information matrix (possible separation)", iteration
            )
        if not np.all(np.isfinite(step)):
            return unavailable("non-finite optimization step", iteration)
        beta_next = beta + step
        if np.max(np.abs(beta_next - beta)) < tolerance:
            beta = beta_next
            converged = True
            break
        beta = beta_next

    if not converged:
        return unavailable(
            "logistic calibration did not converge (possible separation)",
            max_iterations,
        )
    if (
        not np.all(np.isfinite(beta))
        or np.max(np.abs(beta)) > 20
        or np.min(np.diag(information)) < 1e-8
    ):
        return unavailable(
            "unstable coefficients (possible complete or quasi-separation)",
            iteration,
        )
    return {
        "status": "ok",
        "intercept": float(beta[0]),
        "slope": float(beta[1]),
        "reason": None,
        "iterations": int(iteration),
    }
