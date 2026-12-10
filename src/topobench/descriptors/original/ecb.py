"""ORIGINAL Euler characteristic bands (notebook ECB_vectorization).

Reproduces ``euler_mod/k_<k>/*_data_euler_k<k>.txt``. The original ran the same
integer sums with PyTorch on the GPU; they are written here with NumPy (same
result). Settings: THRESH = 0.5 (>=), INVERT = True.

Difference with Section 5.3 (corrected in ``topobench.descriptors.ecb``):
INVERT = True computes the bands on the NON-conductive phase; the article
states the conductive phase.
"""

import numpy as np

INVERT = True
THRESH = 0.5
ROUND_DEC = 6
EXPECTED_N = 80
SCALES = [2, 4, 5, 8, 10, 16, 20, 40, 80]
FMT = "%.6f"


def load_txt_to_grid(txt_path):
    data = np.loadtxt(txt_path)
    x = np.round(data[:, 0], ROUND_DEC)
    y = np.round(data[:, 1], ROUND_DEC)
    v = data[:, 2].astype(np.float32)
    xs = np.unique(x); ys = np.unique(y)
    if len(xs) != EXPECTED_N or len(ys) != EXPECTED_N:
        raise ValueError(f"{txt_path}: wrong grid size")
    x_to_i = {val: i for i, val in enumerate(xs)}
    y_to_j = {val: j for j, val in enumerate(ys)}
    img = np.zeros((EXPECTED_N, EXPECTED_N), dtype=np.float32)
    for xv, yv, val in zip(x, y, v):
        img[y_to_j[yv], x_to_i[xv]] = val
    # normalise to [0, 1] for safety
    ptp = img.max() - img.min()
    if ptp > 0:
        img = (img - img.min()) / ptp
    return img


def binarize(img):
    b = (img >= THRESH).astype(np.int32)
    return (1 - b) if INVERT else b


def euler_characteristic_2d(b):
    """chi = pixels - (horizontal + vertical 4-neighbour pairs) + full 2x2 blocks."""
    n1 = b.sum()
    eh = (b[:, :-1] * b[:, 1:]).sum() if b.shape[1] > 1 else 0
    ev = (b[:-1, :] * b[1:, :]).sum() if b.shape[0] > 1 else 0
    f = (b[:-1, :-1] * b[:-1, 1:] * b[1:, :-1] * b[1:, 1:]).sum() if (b.shape[0] > 1 and b.shape[1] > 1) else 0
    return int(n1 - (eh + ev) + f)


def compute(txt_path, k=2):
    bimg = binarize(load_txt_to_grid(txt_path))
    n_bands = EXPECTED_N // k
    ECx = [euler_characteristic_2d(bimg[:, i*k:(i+1)*k]) for i in range(n_bands)]
    ECy = [euler_characteristic_2d(bimg[j*k:(j+1)*k, :]) for j in range(n_bands)]
    return np.array(ECx + ECy, dtype=np.float32)
