"""Euler characteristic bands (ECB) of the conductive phase.

The 80 x 80 image is cut into vertical bands of k columns (ECx) and horizontal
bands of k rows (ECy); the Euler characteristic of the conductive phase in each
band is computed from cell counts (Eq. 25), without filtration. Output:
[ECx (80/k values) | ECy (80/k values)]. The article reports k = 2 (80 values);
the bands for the other scales are written as well, as in the original script.

Correction with respect to the original script: the original inverted the
image and computed the bands on the NON-conductive phase; Section 5.3 states
the conductive phase.
"""

import numpy as np
from .common import load_geometry, euler_characteristic

SCALES = (2, 4, 5, 8, 10, 16, 20, 40, 80)
K_REPORTED = 2
SIZE = 2 * 80 // K_REPORTED
FMT = "%.6f"


def bands(b, k):
    n = b.shape[1] // k
    ecx = [euler_characteristic(b[:, i * k:(i + 1) * k]) for i in range(n)]
    ecy = [euler_characteristic(b[j * k:(j + 1) * k, :]) for j in range(b.shape[0] // k)]
    return np.array(ecx + ecy, dtype=float)


def compute(txt_path, k=K_REPORTED):
    """Return the ECB vector (k = 2 by default: 80 values)."""
    return bands(load_geometry(txt_path), k)


def compute_all_scales(txt_path):
    """Return {k: ECB vector} for every scale in SCALES."""
    b = load_geometry(txt_path)
    return {k: bands(b, k) for k in SCALES if 80 % k == 0}
