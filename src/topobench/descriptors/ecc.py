"""Euler characteristic curve (ECC): chi(t) of the sublevel set
{Manhattan distance <= t} for t = 0, 1, ..., 79, computed from cell counts on
the vertex-based cubical complex (Eq. 25). 80 values.

By the Euler-Poincare formula chi(t) = beta0(t) - beta1(t), so the curve is
consistent with the persistence diagrams used by SV, PL and PI (checked in
scripts/verify_descriptors.py).
"""

import numpy as np
from .common import load_geometry, manhattan_distance, euler_characteristic

T = 80
SIZE = T
FMT = "%d"


def compute(txt_path):
    """Return the 80-value ECC of one geometry file."""
    dist = manhattan_distance(load_geometry(txt_path))
    return np.array([euler_characteristic(dist <= t) for t in range(T)], dtype=float)
