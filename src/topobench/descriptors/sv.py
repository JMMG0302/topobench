"""Simple vectorization (SV): the K0 = 20 largest H0 lifetimes followed by the
K1 = 20 largest H1 lifetimes, in decreasing order, zero-padded (40 values)."""

import numpy as np
from .common import load_geometry, manhattan_distance, persistence_diagrams

K0, K1 = 20, 20
SIZE = K0 + K1
FMT = "%.2f"          # same text format as the original files


def _top_k(lifetimes, k):
    out = np.zeros(k)
    s = np.sort(lifetimes)[::-1][:k]
    out[:len(s)] = s
    return out


def compute(txt_path):
    """Return the 40-value SV vector of one geometry file."""
    h0, h1 = persistence_diagrams(manhattan_distance(load_geometry(txt_path)))
    p0 = h0[:, 1] - h0[:, 0]
    p1 = h1[:, 1] - h1[:, 0]
    p1 = p1[p1 > 0]
    return np.concatenate([_top_k(p0, K0), _top_k(p1, K1)])
