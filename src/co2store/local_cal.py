"""Local offset correction and local conformal margin."""
from __future__ import annotations

import numpy as np

from .conformal import abs_residual_quantile, coverage


def apply_offset(yhat: np.ndarray, local_resid: np.ndarray) -> np.ndarray:
    return yhat - float(np.median(local_resid))


def local_margin(local_resid: np.ndarray, alpha: float = 0.1) -> float:
    return abs_residual_quantile(local_resid, alpha)


def evaluate_intervals(y: np.ndarray, yhat: np.ndarray, margin: float) -> dict:
    lo, hi = yhat - margin, yhat + margin
    return {
        "coverage": coverage(y, lo, hi),
        "width": float(2 * margin),
        "mae": float(np.mean(np.abs(y - yhat))),
    }
