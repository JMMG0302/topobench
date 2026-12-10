"""Persistence image used as a vector (PI_VEC): the PI_IMG tensor
(2 x 32 x 32) flattened to 2048 values, so both strategies use the same
persistence images and differ only in how the network reads them.

(The original PI_VEC files were written during geometry generation with a
different filtration, the 0/1 pixel values; see descriptors.original.)
"""

import numpy as np
from . import pi_img

SIZE = 2 * 32 * 32
FMT = "%.8g"


def compute(txt_path):
    return pi_img.compute(txt_path).reshape(-1).astype(float)
