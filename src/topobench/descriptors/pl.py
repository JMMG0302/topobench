"""Persistence landscapes (PL).

H0 and H1 diagrams are scaled by 2 (so that the landscape peaks, which lie at
half-integers of the integer distance filtration, fall on the integer grid),
and the first K = 5 landscape functions are sampled at t = 0, 1, ..., T - 1
with T = 40. Output: [H0: 5 x 40 | H1: 5 x 40] = 400 values.

Bars that extend beyond the sampling window (scaled death > T) are truncated;
``compute`` reports how much of the landscape falls outside the window so the
recomputation can log it.
"""

import numpy as np
from .common import load_geometry, manhattan_distance, persistence_diagrams

K = 5
T = 40
SCALE = 2
SIZE = 2 * K * T
FMT = "%.6f"


def landscape(pairs, K=K, T=T):
    """First K landscape functions of a diagram, sampled at t = 0..T-1.
    lambda_k(t) = k-th largest of max(0, min(t - b, d - t))."""
    L = np.zeros((K, T))
    if len(pairs) == 0:
        return L
    b = pairs[:, 0][:, None]
    d = pairs[:, 1][:, None]
    t = np.arange(T)[None, :]
    tent = np.maximum(0.0, np.minimum(t - b, d - t))     # (n_bars, T)
    tent = -np.sort(-tent, axis=0)                         # descending per t
    k = min(K, tent.shape[0])
    L[:k] = tent[:k]
    return L


def compute(txt_path, return_overflow=False):
    """Return the 400-value PL vector of one geometry file.

    With ``return_overflow=True`` also returns the largest scaled death time
    (> T means part of a landscape lies outside the window)."""
    h0, h1 = persistence_diagrams(manhattan_distance(load_geometry(txt_path)))
    h0, h1 = SCALE * h0, SCALE * h1
    vec = np.concatenate([landscape(h0).ravel(), landscape(h1).ravel()])
    if return_overflow:
        deaths = np.concatenate([h0[:, 1], h1[:, 1]]) if (len(h0) + len(h1)) else np.zeros(1)
        return vec, float(deaths.max())
    return vec
