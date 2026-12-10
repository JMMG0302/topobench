"""Shared building blocks of the corrected descriptors (Section 5.3)."""

import numpy as np
from scipy.ndimage import distance_transform_cdt

try:
    import gudhi
except Exception:          # pragma: no cover
    gudhi = None


def load_geometry(txt_path, round_decimals=6):
    """Read an ``x y v`` geometry file and return the binary grid.

    Rows follow y and columns follow x (same orientation as all original
    scripts). ``1`` = conductive material (v > 0.5), ``0`` = non-conductive.
    """
    data = np.loadtxt(txt_path)
    x = np.round(data[:, 0], round_decimals)
    y = np.round(data[:, 1], round_decimals)
    xs, ix = np.unique(x, return_inverse=True)
    ys, iy = np.unique(y, return_inverse=True)
    img = np.zeros((ys.size, xs.size), dtype=float)
    img[iy, ix] = data[:, 2]
    return (img > 0.5).astype(np.uint8)


def manhattan_distance(conductive):
    """Manhattan (taxicab) distance of every pixel to the nearest conductive
    pixel (0 on the conductive phase). This is the filtration function."""
    return distance_transform_cdt(conductive == 0, metric="taxicab").astype(float)


def persistence_diagrams(dist):
    """Persistence diagrams of the sublevel filtration of ``dist`` on the
    vertex-based cubical complex (conductive 4-connected, holes 8-connected).

    Returns
    -------
    h0 : ndarray (n0, 2)  finite H0 bars [birth, death]. The single essential
         class (the whole image, born at 0, never dies) is left out, as in
         the original code.
    h1 : ndarray (n1, 2)  H1 bars [birth, death] (all finite: the full grid
         has no holes).
    """
    if gudhi is None:
        raise ImportError("GUDHI is required: pip install gudhi")
    cc = gudhi.CubicalComplex(vertices=dist)
    cc.compute_persistence(homology_coeff_field=2, min_persistence=0.0)
    h0 = np.asarray(cc.persistence_intervals_in_dimension(0), dtype=float).reshape(-1, 2)
    h1 = np.asarray(cc.persistence_intervals_in_dimension(1), dtype=float).reshape(-1, 2)
    h0 = h0[np.isfinite(h0[:, 1])]
    h1 = h1[np.isfinite(h1[:, 1])]
    return h0, h1


def euler_characteristic(b):
    """Euler characteristic of a binary image on the vertex-based cubical
    complex, from cell counts (Eq. 25): chi = V - E_h - E_v + F, where
    V = pixels, E_h / E_v = horizontally / vertically adjacent pixel pairs and
    F = fully occupied 2 x 2 blocks."""
    b = (np.asarray(b) != 0).astype(np.int64)
    V = b.sum()
    Eh = (b[:, :-1] * b[:, 1:]).sum() if b.shape[1] > 1 else 0
    Ev = (b[:-1, :] * b[1:, :]).sum() if b.shape[0] > 1 else 0
    F = (b[:-1, :-1] * b[:-1, 1:] * b[1:, :-1] * b[1:, 1:]).sum() if min(b.shape) > 1 else 0
    return int(V - Eh - Ev + F)
