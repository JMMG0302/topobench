"""Persistence image used as an image (PI_IMG): 2 channels (H0, H1), 32 x 32.

Parameters as in the original script: lifetimes below 0.3 (H0) and 0.2 (H1)
are discarded; each bar (b, d) is mapped to (birth, persistence) = (b, d - b);
Gaussian kernels with sigma = 1.5, weighted by persistence, are summed on a
32 x 32 grid covering birth in [0, 10] and persistence in [0, 10]; each channel
is divided by its maximum.
"""

import numpy as np
from .common import load_geometry, manhattan_distance, persistence_diagrams

N_BINS = (32, 32)
SIGMA = 1.5
B_MAX, P_MAX = 10, 10
MIN_PERS = (0.3, 0.2)      # H0, H1
SHAPE = (2,) + N_BINS


def persistence_image(pairs, n_bins=N_BINS, sigma=SIGMA, B=B_MAX, P=P_MAX):
    if len(pairs) == 0:
        return np.zeros(n_bins, dtype=np.float32)
    diagram = np.column_stack([pairs[:, 0], pairs[:, 1] - pairs[:, 0]])
    bx = np.linspace(0, B, n_bins[0])
    px = np.linspace(0, P, n_bins[1])
    Bx, Px = np.meshgrid(bx, px)
    img = np.zeros_like(Bx)
    for b, p in diagram:
        img += p * np.exp(-((Bx - b) ** 2 + (Px - p) ** 2) / (2 * sigma ** 2))
    img = img / (np.max(img) + 1e-8)
    return img.astype(np.float32)


def compute(txt_path):
    """Return the (2, 32, 32) persistence image of one geometry file."""
    h0, h1 = persistence_diagrams(manhattan_distance(load_geometry(txt_path)))
    h0 = h0[(h0[:, 1] - h0[:, 0]) > MIN_PERS[0]]
    h1 = h1[(h1[:, 1] - h1[:, 0]) > MIN_PERS[1]]
    return np.stack([persistence_image(h0), persistence_image(h1)], axis=0)
