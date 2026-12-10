"""Read the descriptor archives written by scripts/02_compute_descriptors.py."""

import os
import numpy as np

from .. import config


def load(name, paths=None):
    """Return ``(X, regime, id)`` for a descriptor.

    ``X`` is float32 with one row per geometry. ``PI_VEC`` is ``PI_IMG``
    reshaped to (N, 2048); ``PI_IMG`` keeps its (N, 2, 32, 32) shape.
    """
    paths = paths or config.load_paths()
    src = "PI_IMG" if name == "PI_VEC" else name
    f = os.path.join(config.output_dir(paths, "descriptors"), "descriptors", f"{src}.npz")
    with np.load(f) as z:
        X, regime, ids = z["X"], z["regime"], z["id"]
    if name == "PI_VEC":
        X = X.reshape(len(X), -1)
    return X, regime, ids
