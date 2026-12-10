"""ORIGINAL Euler characteristic curve (files ``ECC/*_data.txt``).

The script that wrote these files was not kept. The rule below was
reconstructed and reproduces the files exactly (checked on islands samples
001, 002 and 500, and by scripts/verify_descriptors.py):

    chi(t) = (number of 4-connected conductive components)
             - (number of enclosed holes, labelled with 4-connectivity)

for the sublevel sets {Manhattan distance <= t}, t = 0..79.

Difference with Section 5.3 (corrected in ``topobench.descriptors.ecc``):
holes are 4-connected instead of 8-connected, so chi(t) differs from
V - E_h - E_v + F (Eq. 25). (Notebook ECC_vectorization computes a different,
161-value descriptor that was not used in training.)
"""

import numpy as np
from scipy.ndimage import label

from .sv import load_txt_as_image, binarize, compute_distance, get_holes

FOUR = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])
FMT = "%d"


def compute(txt_path):
    dist = compute_distance(binarize(load_txt_as_image(txt_path)))
    out = []
    for t in range(80):
        b = (dist <= t).astype(np.uint8)
        n_comp = label(b, FOUR)[1]
        n_holes = len(get_holes(b.astype(bool)))
        out.append(n_comp - n_holes)
    return np.array(out, dtype=float)
