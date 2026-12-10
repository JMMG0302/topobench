"""Shared utilities for the generated microstructures.

Originally ``microstructure_tools.py`` (identical copy written by all five
generation notebooks).

Contents
--------
1. Re-meshing an (x, y, v) file onto a regular N x N grid.
2. Saving a binary grid as a PNG image (the image read by the CNN branch).
3. Exporting a binary grid as a COMSOL triangle mesh (.txt).
4. Majority-vote morphological smoothing.
5. Persistence images with GUDHI (used only for the original PI_VEC files
   written during generation; the PI_VEC used in the re-run is computed in
   ``topobench.descriptors``).

Only one change with respect to the original file: ``plt.cm.get_cmap(name, 2)``
was removed in matplotlib 3.9, so it is replaced by its exact equivalent
``matplotlib.colormaps[name].resampled(2)`` (same 2-level colormap).
"""

import os
from datetime import datetime

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

# Optional: SciPy cKDTree for fast nearest-neighbour look-up
try:
    from scipy.spatial import cKDTree
except Exception:
    cKDTree = None

# Optional: GUDHI for persistence diagrams / images
try:
    import gudhi as gd
except Exception:
    gd = None


# ============================================================
# 1. RE-MESHING TO N x N (DEFAULT 80 x 80)
# ============================================================

def _nearest_neighbor_map(points_in, values_in, points_grid):
    """Brute-force nearest-neighbour map (fallback when cKDTree is missing).

    Parameters
    ----------
    points_in : ndarray (N, 2)    input points (x, y)
    values_in : ndarray (N,)      value at each input point
    points_grid : ndarray (M, 2)  grid points where values are needed

    Returns
    -------
    v_out : ndarray (M,)  value of the nearest input point for each grid point
    """
    N = points_in.shape[0]
    M = points_grid.shape[0]
    v_out = np.zeros(M, dtype=values_in.dtype)
    for i in range(M):
        dif = points_in - points_grid[i]
        # squared Euclidean distance
        d2 = np.einsum("ij,ij->i", dif, dif)
        idx = np.argmin(d2)
        v_out[i] = values_in[idx]
    return v_out


def remesh_to_grid(input_file, n_side=80):
    """Load a three-column text file ``x y v`` and map it onto an
    ``n_side x n_side`` regular grid by nearest-neighbour interpolation.

    Returns
    -------
    grid : ndarray (n_side, n_side), int
    xg, yg : ndarray (n_side,)  grid coordinates
    """
    data = np.loadtxt(input_file)
    x_in = data[:, 0]
    y_in = data[:, 1]
    v_in = data[:, 2].astype(int)

    xmin, xmax = x_in.min(), x_in.max()
    ymin, ymax = y_in.min(), y_in.max()

    nx = ny = int(n_side)
    xg = np.linspace(xmin, xmax, nx)
    yg = np.linspace(ymin, ymax, ny)
    Xg, Yg = np.meshgrid(xg, yg)

    pts_grid = np.column_stack([Xg.ravel(), Yg.ravel()])
    pts_in   = np.column_stack([x_in, y_in])

    if cKDTree is not None:
        tree = cKDTree(pts_in)
        _, idxs = tree.query(pts_grid, k=1)
        v_grid = v_in[idxs].reshape(ny, nx)
    else:
        v_flat = _nearest_neighbor_map(pts_in, v_in, pts_grid)
        v_grid = v_flat.reshape(ny, nx)

    return v_grid.astype(int), xg, yg


# ============================================================
# 2. SAVE A GRID AS A PNG IMAGE
# ============================================================

def save_grid_png(grid, x_coords, y_coords, outfile,
                  title=None, figsize=(4, 4), dpi=150,
                  cmap_name="gray_r"):
    """Save a binary grid as a PNG with matplotlib.

    The PNG (including its title text) is the image read by the CNN branch,
    so its appearance must not be changed.

    Parameters
    ----------
    grid : ndarray (ny, nx)          values 0/1
    x_coords, y_coords : array-like  coordinates; np.unique() gives the extent
    outfile : str                    output path (.png)
    title : str or None              figure title
    figsize : tuple                  figure size in inches
    dpi : int                        output resolution
    cmap_name : str                  colormap (default 'gray_r': 1 = black)
    """
    grid = np.asarray(grid)
    x_coords = np.asarray(x_coords)
    y_coords = np.asarray(y_coords)

    ux = np.unique(x_coords)
    uy = np.unique(y_coords)

    fig, ax = plt.subplots(figsize=figsize)
    # Strictly binary colormap (2 levels).
    # Original: plt.cm.get_cmap(cmap_name, 2) -- identical result.
    cmap = matplotlib.colormaps[cmap_name].resampled(2)

    ax.imshow(grid.astype(int), cmap=cmap, origin="lower",
              extent=[ux.min(), ux.max(), uy.min(), uy.max()],
              vmin=0, vmax=1)

    if title is not None:
        ax.set_title(title, fontsize=10)
    ax.axis("off")

    outfile = os.path.abspath(outfile)
    os.makedirs(os.path.dirname(outfile), exist_ok=True)
    fig.savefig(outfile, dpi=dpi)
    plt.close(fig)


# ============================================================
# 3. EXPORT TO A COMSOL MESH (.TXT)
# ============================================================

def export_grid_to_comsol_mesh(grid, x_flat, y_flat, outfile,
                               model_name="export_from_python",
                               version_str="6.4",
                               length_unit="m"):
    """Export a binary grid as a 2-D triangle mesh in COMSOL text format.

    Nodes are the Cartesian product of unique(x) and unique(y); every active
    cell (grid[j, i] == 1) becomes two triangles.

    Parameters
    ----------
    grid : ndarray (ny, nx)          0/1 phases
    x_flat, y_flat : array-like      node coordinates (used to rebuild ux, uy)
    outfile : str                    output text file
    model_name, version_str, length_unit : str  COMSOL header fields
    """
    grid = (np.asarray(grid) != 0)
    x_flat = np.asarray(x_flat)
    y_flat = np.asarray(y_flat)

    ux = np.unique(x_flat)
    uy = np.unique(y_flat)
    nx = ux.size
    ny = uy.size

    if grid.shape != (ny, nx):
        raise ValueError(
            f"Inconsistent dimensions: grid.shape={grid.shape}, "
            f"expected ({ny}, {nx})"
        )

    # Nodes
    nodes = []
    for j in range(ny):
        for i in range(nx):
            nodes.append([ux[i], uy[j]])
    nodes = np.array(nodes, dtype=float)
    n_nodes = len(nodes)

    def node_id(i, j):
        # 1-based indices, row-major order
        return j * nx + i + 1

    # Triangles (only where grid[j, i] == 1)
    triangles = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            if grid[j, i]:
                n00 = node_id(i,   j)
                n10 = node_id(i+1, j)
                n01 = node_id(i,   j+1)
                n11 = node_id(i+1, j+1)
                triangles.append([n00, n10, n01])
                triangles.append([n10, n11, n01])

    triangles = np.array(triangles, dtype=int)
    n_elems = len(triangles)

    # Write the COMSOL mesh file (header text kept exactly as in the
    # original files)
    outfile = os.path.abspath(outfile)
    os.makedirs(os.path.dirname(outfile), exist_ok=True)

    date_str = datetime.now().strftime("%b %d %Y, %H:%M")
    with open(outfile, "w") as f:
        f.write(f"% Model: {model_name}\n")
        f.write(f"% Version: {version_str}\n")
        f.write(f"% Date: {date_str}\n")
        f.write("% Dimension: 2\n")
        f.write(f"% Nodes: {n_nodes}\n")
        f.write(f"% Elements: {n_elems}\n")
        f.write("% Expressions: 0\n")
        f.write("% Description: microestructura exportada desde Python\n")
        f.write(f"% Length unit: {length_unit}\n")
        f.write("% Coordinates\n")
        for px, py in nodes:
            f.write(f"{px:.15g} {py:.15g}\n")
        f.write("% Elements (triangles)\n")
        for a, b, c in triangles:
            f.write(f"{a} {b} {c}\n")


# ============================================================
# 4. MAJORITY-VOTE MORPHOLOGICAL SMOOTHING
# ============================================================

def postprocess_grid(grid, radius=1, p_thr=0.6, n_iter=3):
    """Majority-vote smoothing of a binary grid.

    At each iteration, the fraction p1 of active cells in a square
    neighbourhood of half-width ``radius`` is computed for every cell:

    * p1 >= p_thr     and cell is 0 -> set to 1
    * p1 <= 1 - p_thr and cell is 1 -> set to 0

    This removes isolated pixels, fills small gaps and smooths edges.

    Returns
    -------
    grid_post : ndarray of bool
    """
    g = (np.asarray(grid) != 0).astype(int)
    ny, nx = g.shape

    for _ in range(n_iter):
        g_new = g.copy()
        for j in range(ny):
            j0 = max(0, j - radius)
            j1 = min(ny, j + radius + 1)
            for i in range(nx):
                i0 = max(0, i - radius)
                i1 = min(nx, i + radius + 1)
                patch = g[j0:j1, i0:i1]
                p1 = patch.mean()
                if p1 >= p_thr and g[j, i] == 0:
                    g_new[j, i] = 1
                elif p1 <= (1.0 - p_thr) and g[j, i] == 1:
                    g_new[j, i] = 0
        g = g_new

    return (g != 0)


# ============================================================
# 5. TOPOLOGY: PERSISTENCE IMAGES WITH GUDHI
#    (original PI_VEC files written during generation)
# ============================================================

def _ensure_gudhi():
    """Raise a clear ImportError if GUDHI is not installed."""
    if gd is None:
        raise ImportError(
            "The 'gudhi' package is not installed. Install it with "
            "'pip install gudhi' or 'conda install -c conda-forge gudhi'."
        )


def load_structure_as_image(txt_path, round_decimals=6):
    """Load an (x, y, v) text file and rebuild the 2-D image.

    Parameters
    ----------
    txt_path : str
    round_decimals : int or None
        Round x and y before mapping, to make the float look-up robust.

    Returns
    -------
    img : ndarray (ny, nx)
    xs, ys : ndarray  sorted unique x and y values
    """
    data = np.loadtxt(txt_path)
    x = data[:, 0]
    y = data[:, 1]
    v = data[:, 2]

    if round_decimals is not None:
        x = np.round(x, round_decimals)
        y = np.round(y, round_decimals)

    xs = np.unique(x)
    ys = np.unique(y)

    nx = len(xs)
    ny = len(ys)

    # (x, y) -> image indices
    x_to_idx = {val: i for i, val in enumerate(xs)}
    y_to_idx = {val: i for i, val in enumerate(ys)}

    img = np.zeros((ny, nx), dtype=float)

    for xv, yv, val in zip(x, y, v):
        ix = x_to_idx[xv]
        iy = y_to_idx[yv]
        img[iy, ix] = val

    return img, xs, ys


def image_to_cubical_complex(img):
    """GUDHI cubical complex of a 2-D image; sublevel filtration of the pixel
    values (pixels are top-dimensional cells)."""
    _ensure_gudhi()
    ny, nx = img.shape
    top_cells = img.astype(float).ravel(order='C')
    cc = gd.CubicalComplex(
        dimensions=[ny, nx],
        top_dimensional_cells=top_cells
    )
    return cc


def compute_persistence_diagrams_from_image(img, max_dim=1, min_persistence=0.0):
    """Persistence diagrams H_0 ... H_max_dim of an image.

    Returns
    -------
    dgms : list of ndarray (n_d, 2)  [birth, death] for each dimension d
    """
    _ensure_gudhi()
    cc = image_to_cubical_complex(img)
    cc.compute_persistence(homology_coeff_field=2,
                           min_persistence=min_persistence)

    dgms = []
    for dim in range(max_dim + 1):
        dgm = np.array(cc.persistence_intervals_in_dimension(dim))
        dgms.append(dgm)
    return dgms


def diagram_to_persistence_image(
    diagram,
    birth_range=None,
    pers_range=None,
    n_bins=(32, 32),
    sigma=0.01,
    weight="linear"
):
    """Persistence image of a diagram (array N x 2 of [birth, death]).

    Parameters
    ----------
    diagram : ndarray (N, 2)
    birth_range, pers_range : (min, max) or None  global ranges if given
    n_bins : (W, H)   convention (columns, rows)
    sigma : float     Gaussian standard deviation
    weight : {"linear", "sq", "ones"}  weighting by persistence

    Returns
    -------
    image : ndarray (H, W)
    """
    if diagram.size == 0:
        return np.zeros((n_bins[1], n_bins[0]), dtype=float)

    # Drop bars with infinite death
    finite_mask = np.isfinite(diagram[:, 1])
    dgm_finite = diagram[finite_mask]
    if dgm_finite.size == 0:
        return np.zeros((n_bins[1], n_bins[0]), dtype=float)

    births = dgm_finite[:, 0]
    deaths = dgm_finite[:, 1]
    pers = deaths - births

    # Ranges (global if given, local otherwise)
    if birth_range is None:
        b_min, b_max = births.min(), births.max()
    else:
        b_min, b_max = birth_range

    if pers_range is None:
        p_min, p_max = pers.min(), pers.max()
    else:
        p_min, p_max = pers_range

    # Avoid degenerate ranges
    if b_max == b_min:
        b_max = b_min + 1e-6
    if p_max == p_min:
        p_max = p_min + 1e-6

    bx_edges = np.linspace(b_min, b_max, n_bins[0] + 1)
    px_edges = np.linspace(p_min, p_max, n_bins[1] + 1)
    bx_centers = (bx_edges[:-1] + bx_edges[1:]) / 2.0
    px_centers = (px_edges[:-1] + px_edges[1:]) / 2.0

    B, P = np.meshgrid(bx_centers, px_centers)  # shape (H, W)

    image = np.zeros_like(B, dtype=float)

    # weights
    if weight == "linear":
        w = pers
    elif weight == "sq":
        w = pers ** 2
    else:
        w = np.ones_like(pers)

    # Sum of Gaussians
    for (b_i, p_i, w_i) in zip(births, pers, w):
        image += w_i * np.exp(-((B - b_i) ** 2 + (P - p_i) ** 2) / (2 * sigma ** 2))

    return image


def compute_global_birth_pers_ranges_for_dataset(
    txt_paths,
    max_dim=1,
    min_persistence=0.0,
    round_decimals=6
):
    """Global birth and persistence ranges over all files, so that the
    persistence images of a dataset are comparable.

    Returns ``birth_range, pers_range``; (0, 1) for both if the dataset has no
    finite bar.
    """
    _ensure_gudhi()
    all_births = []
    all_pers = []

    for path in txt_paths:
        img, _, _ = load_structure_as_image(path, round_decimals=round_decimals)
        dgms = compute_persistence_diagrams_from_image(
            img, max_dim=max_dim, min_persistence=min_persistence
        )
        for dgm in dgms:
            if dgm.size == 0:
                continue
            finite_mask = np.isfinite(dgm[:, 1])
            dgm_finite = dgm[finite_mask]
            if dgm_finite.size == 0:
                continue
            births = dgm_finite[:, 0]
            deaths = dgm_finite[:, 1]
            pers = deaths - births
            if births.size > 0:
                all_births.append(births)
            if pers.size > 0:
                all_pers.append(pers)

    if len(all_births) == 0 or len(all_pers) == 0:
        # Safe fallback
        return (0.0, 1.0), (0.0, 1.0)

    all_births = np.concatenate(all_births)
    all_pers = np.concatenate(all_pers)

    birth_range = (float(all_births.min()), float(all_births.max()))
    pers_range = (float(all_pers.min()), float(all_pers.max()))
    return birth_range, pers_range


def build_persistence_image_tensor(
    txt_paths,
    homology_dims=(0, 1),
    n_bins=(32, 32),
    sigma=0.01,
    min_persistence=0.0,
    round_decimals=6
):
    """Tensor of persistence images for a list of files.

    Returns
    -------
    X_cnn : ndarray (N, C, H, W)  C = len(homology_dims), (H, W) = n_bins[::-1]
    """
    _ensure_gudhi()
    max_dim = max(homology_dims)

    # 1) global ranges over the whole dataset
    birth_range, pers_range = compute_global_birth_pers_ranges_for_dataset(
        txt_paths, max_dim=max_dim, min_persistence=min_persistence, round_decimals=round_decimals
    )

    all_images = []

    for path in txt_paths:
        img, _, _ = load_structure_as_image(path, round_decimals=round_decimals)
        dgms = compute_persistence_diagrams_from_image(
            img, max_dim=max_dim, min_persistence=min_persistence
        )

        channels = []
        for dim in homology_dims:
            dgm = dgms[dim]
            pi = diagram_to_persistence_image(
                dgm,
                birth_range=birth_range,
                pers_range=pers_range,
                n_bins=n_bins,
                sigma=sigma,
                weight="linear"
            )
            channels.append(pi)

        # (C, H, W) with H = n_bins[1], W = n_bins[0]
        img_pi = np.stack(channels, axis=0)
        all_images.append(img_pi)

    # (N, C, H, W)
    X_cnn = np.stack(all_images, axis=0)
    return X_cnn


def build_persistence_image_vectors(
    txt_paths,
    homology_dims=(0, 1),
    n_bins=(32, 32),
    sigma=0.01,
    min_persistence=0.0,
    round_decimals=6
):
    """Flattened persistence images, one vector of length C*H*W per file."""
    X = build_persistence_image_tensor(
        txt_paths=txt_paths,
        homology_dims=homology_dims,
        n_bins=n_bins,
        sigma=sigma,
        min_persistence=min_persistence,
        round_decimals=round_decimals
    )
    N, C, H, W = X.shape
    return X.reshape(N, C * H * W)
