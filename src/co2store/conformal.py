from __future__ import annotations
import numpy as np


def abs_residual_quantile(residuals: np.ndarray, alpha: float = 0.1) -> float:
    r = np.abs(np.asarray(residuals, dtype=float))
    r = r[np.isfinite(r)]
    n = len(r)
    if n == 0:
        return float("nan")
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    k = min(max(k, 1), n)
    return float(np.sort(r)[k - 1])


def coverage(y, lo, hi) -> float:
    y, lo, hi = map(lambda a: np.asarray(a, dtype=float), (y, lo, hi))
    m = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    if not m.any():
        return float("nan")
    return float(np.mean((y[m] >= lo[m]) & (y[m] <= hi[m])))
