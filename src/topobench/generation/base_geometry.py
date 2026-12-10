"""Helpers shared by the topology-optimized families ("max" and "optimal").

These functions were duplicated, identically, in ``randomiser_generator_max.py``
and ``randomiser_generator_max_2.py``. Code unchanged; comments translated.

The base geometry is ``TopoData_processed.txt`` (topology-optimized layout,
x y v triplets). Its location is given by ``topo_base_file`` in
``configs/paths.yaml``; scripts/01_generate.py passes it to the generators
through the environment variable TOPO_BASE_FILE.
"""

import numpy as np


def load_grid_from_triplets(txt_path, round_decimals=6):
    """Read an (x, y, v) text file and rebuild the 2-D grid.

    Returns
    -------
    grid : ndarray (ny, nx), uint8 with 0/1
    xs : ndarray (nx,), ys : ndarray (ny,)
    """
    data = np.loadtxt(txt_path)
    x = data[:, 0]; y = data[:, 1]; v = data[:, 2]
    if round_decimals is not None:
        x = np.round(x, round_decimals)
        y = np.round(y, round_decimals)

    xs, ix = np.unique(x, return_inverse=True)
    ys, iy = np.unique(y, return_inverse=True)
    nx = xs.size; ny = ys.size

    grid = np.zeros((ny, nx), dtype=np.uint8)
    grid[iy, ix] = (v > 0.5).astype(np.uint8)
    return grid, xs, ys


def remesh_grid_to_N(grid_in, xs_in, ys_in, N=80):
    """Map an ny x nx grid onto N x N by nearest index. Returns a copy if the
    grid is already N x N."""
    ny, nx = grid_in.shape
    if ny == N and nx == N:
        return grid_in.copy(), xs_in, ys_in

    # target indices
    yy = np.linspace(0, ny - 1, N)
    xx = np.linspace(0, nx - 1, N)
    yi = np.round(yy).astype(int)
    xi = np.round(xx).astype(int)

    grid_out = grid_in[yi[:, None], xi[None, :]].astype(np.uint8)
    xs_out = np.linspace(0.0, 1.0, N)
    ys_out = np.linspace(0.0, 1.0, N)
    return grid_out, xs_out, ys_out


def count_neighbors_4(grid):
    """Number of active 4-neighbours of every cell."""
    g = (grid != 0).astype(np.uint8)
    ny, nx = g.shape
    ones = np.zeros_like(g, dtype=np.uint8)
    ones[1:, :]  += g[:-1, :]
    ones[:-1, :] += g[1:, :]
    ones[:, 1:]  += g[:, :-1]
    ones[:, :-1] += g[:, 1:]
    return ones


def adjust_phi_with_anchor(grid, phi_target, anchor_mask, rng):
    """Add or remove active cells until the volume fraction equals
    ``phi_target``, never switching off a cell of the anchor.

    * Too few 1s: switch on random 0-cells that have >= 1 active neighbour.
    * Too many 1s: switch off random 1-cells outside the anchor, preferring
      cells with few neighbours (<= 1, then <= 2, ...).
    """
    g = (grid != 0).astype(np.uint8)
    total = g.size
    need = int(round(phi_target * total)) - int(g.sum())

    if need == 0:
        return g

    neigh = count_neighbors_4(g)
    flat = g.ravel()
    anchor_flat = anchor_mask.ravel()

    if need > 0:
        zero_idx = np.where(flat == 0)[0]
        cand = zero_idx[neigh.ravel()[zero_idx] >= 1]
        rng.shuffle(cand)
        take = cand[:need]
        flat[take] = 1
        return flat.reshape(g.shape)

    else:
        one_idx = np.where((flat == 1) & (~anchor_flat))[0]
        if len(one_idx) == 0:
            return g
        neigh_flat = neigh.ravel()
        remaining = -need
        for thr in (1, 2, 3, 4):
            cand = one_idx[neigh_flat[one_idx] <= thr]
            rng.shuffle(cand)
            take = cand[:remaining]
            flat[take] = 0
            remaining -= len(take)
            if remaining <= 0:
                break
        return flat.reshape(g.shape)


def postprocess_majority(grid, radius=1, p_thr=0.6, n_iter=2):
    """Majority-vote smoothing (same rule as tools.postprocess_grid; returns
    uint8)."""
    g = (grid != 0).astype(np.uint8)
    ny, nx = g.shape
    for _ in range(n_iter):
        g_new = g.copy()
        for j in range(ny):
            j0 = max(0, j - radius); j1 = min(ny, j + radius + 1)
            for i in range(nx):
                i0 = max(0, i - radius); i1 = min(nx, i + radius + 1)
                p1 = g[j0:j1, i0:i1].mean()
                if p1 >= p_thr and g[j, i] == 0:
                    g_new[j, i] = 1
                elif p1 <= (1 - p_thr) and g[j, i] == 1:
                    g_new[j, i] = 0
        g = g_new
    return g.astype(np.uint8)
