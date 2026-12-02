"""Drift statistics shared by training (reference distributions) and the API (live checks)."""

from __future__ import annotations

import numpy as np


def psi(expected: list[float], actual: list[float], eps: float = 1e-4) -> float:
    """Population stability index between two binned distributions (proportions)."""
    e = np.clip(np.asarray(expected, float), eps, None)
    a = np.clip(np.asarray(actual, float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))
