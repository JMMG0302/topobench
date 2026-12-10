"""Family "optimal": topology-optimized geometry + simulated-annealing perturbation.

Same base as the "max" family (rotation in [-45, 45] degrees, shift in [-8, 8]
pixels, anchor band), followed by a short simulated annealing that applies
pixel swaps and block swaps. The objective rewards connectivity, left-right
percolation and closeness to the base layout, and penalizes isolated pixels,
perimeter, distance from the target volume fraction and similarity to the
archive (diversity term). Finally phi is adjusted and the layout smoothed.

Originally ``randomiser_generator_max_2.py`` (notebooks Data_optimal and
PI_vecinvolved_in_max_gen, which are identical). Code unchanged except that the
hard-coded Windows path of the base file is replaced by ``base_file=""``
(the file is found through TOPO_BASE_FILE, one of the original search
locations), and the five helpers shared with "max" are imported from
``base_geometry.py``.
"""

import os
import time
import numpy as np
from scipy.ndimage import rotate as nd_rotate

from .base_geometry import (
    load_grid_from_triplets, remesh_grid_to_N, count_neighbors_4,
    adjust_phi_with_anchor, postprocess_majority,
)

# ---------------- connectivity metrics (v2) ----------------

def connected_components_4(grid):
    grid = (grid != 0)
    ny, nx = grid.shape
    labels = -np.ones_like(grid, dtype=int)
    comps = []
    label = 0
    for j in range(ny):
        for i in range(nx):
            if grid[j, i] and labels[j, i] == -1:
                stack = [(j, i)]
                labels[j, i] = label
                size = 0
                while stack:
                    cy, cx = stack.pop()
                    size += 1
                    for dy, dx in [(-1,0),(1,0),(0,-1),(0,1)]:
                        yy, xx = cy+dy, cx+dx
                        if 0 <= yy < ny and 0 <= xx < nx and grid[yy, xx] and labels[yy, xx] == -1:
                            labels[yy, xx] = label
                            stack.append((yy, xx))
                comps.append(size)
                label += 1
    return labels, comps

def percolates_lr(grid):
    grid = (grid != 0)
    ny, nx = grid.shape
    visited = np.zeros_like(grid, dtype=bool)
    from collections import deque
    q = deque()
    ys = np.where(grid[:, 0])[0]
    for y in ys:
        q.append((y, 0)); visited[y, 0] = True
    while q:
        y, x = q.popleft()
        if x == nx - 1:
            return True
        for dy, dx in [(-1,0),(1,0),(0,-1),(0,1)]:
            yy, xx = y+dy, x+dx
            if 0 <= yy < ny and 0 <= xx < nx and grid[yy, xx] and not visited[yy, xx]:
                visited[yy, xx] = True
                q.append((yy, xx))
    return False

def perimeter_measure(grid):
    g = grid.astype(int)
    perim = 0
    perim += np.sum(g[1:, :] != g[:-1, :])
    perim += np.sum(g[:, 1:] != g[:, :-1])
    return perim / g.size

def entropy_local(grid):
    grid = (grid != 0)
    ones = count_neighbors_4(grid)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.zeros_like(ones, dtype=float)
        p = ones / 4.0
    H_local = 4.0 * p * (1.0 - p)
    return H_local.mean()

def connectivity_metrics_v2(grid, original_grid):
    grid = (grid != 0)
    original_grid = (original_grid != 0)
    total = grid.size
    disparity = np.sum(grid != original_grid) / total
    labels, sizes = connected_components_4(grid)
    if sizes:
        n_components = len(sizes)
        largest_frac = max(sizes) / max(1, np.sum(grid))
    else:
        n_components = 0
        largest_frac = 0.0
    percol = percolates_lr(grid)
    ones_neighbors = count_neighbors_4(grid)
    isolated = grid & (ones_neighbors <= 1)
    frac_isolated = isolated.sum() / max(1, grid.sum())
    perim_norm = perimeter_measure(grid)
    entropy = entropy_local(grid)
    return {
        "disparity": disparity,
        "n_components": n_components,
        "largest_frac": largest_frac,
        "percolates_lr": percol,
        "frac_isolated": frac_isolated,
        "perim_norm": perim_norm,
        "entropy": entropy
    }

# ---------------- fitness (v3) ----------------

def representativity_term_v3(grid_s, x, y, grid_orig, n_bins=10):
    s_flat = (grid_s.ravel() != 0)
    o_flat = (grid_orig.ravel() != 0)
    xs = x[s_flat]; ys = y[s_flat]
    xo = x[o_flat]; yo = y[o_flat]
    if xs.size == 0 or xo.size == 0:
        return 0.0
    hist_s, _, _ = np.histogram2d(xs, ys, bins=n_bins, range=[[0,1],[0,1]], density=True)
    hist_o, _, _ = np.histogram2d(xo, yo, bins=n_bins, range=[[0,1],[0,1]], density=True)
    diff = hist_s - hist_o
    dist = np.sqrt(np.sum(diff**2))
    return -dist

def connectivity_term_v3(m, lambda_largest=1.0):
    return -(m["n_components"] - 1) + lambda_largest * m["largest_frac"]

def percolation_term_v3(m):
    return 1.0 if m["percolates_lr"] else 0.0

def isolation_term_v3(m):
    return m["frac_isolated"]

def perimeter_term_v3(m):
    return m["perim_norm"]

def diversity_term_v3(grid_s, archive):
    if archive is None or len(archive) == 0:
        return 0.0
    s = (grid_s.ravel() != 0).astype(int)
    N = s.size
    dmins = []
    for G in archive:
        g = (G.ravel() != 0).astype(int)
        d = np.sum(np.abs(s - g)) / N
        dmins.append(d)
    return min(dmins)

def volume_fraction_term_v3(grid_s, vf_target):
    if vf_target is None:
        return 0.0
    return -abs(grid_s.mean() - vf_target)

def fitness_v3(grid_s, grid_orig, x, y, archive=None, vf_target=None,
               w_conn=1.0, w_perc=2.0, w_iso=1.0, w_perim=0.2, w_repr=1.0, w_div=0.5, w_vf=1.0):
    m = connectivity_metrics_v2(grid_s, grid_orig)
    S_conn  = connectivity_term_v3(m)
    S_perc  = percolation_term_v3(m)
    S_iso   = isolation_term_v3(m)
    S_perim = perimeter_term_v3(m)
    S_repr  = representativity_term_v3(grid_s, x, y, grid_orig)
    S_div   = diversity_term_v3(grid_s, archive)
    S_vf    = volume_fraction_term_v3(grid_s, vf_target)
    F = (w_conn  * S_conn + w_perc  * S_perc - w_iso   * S_iso - w_perim * S_perim +
         w_repr  * S_repr + w_div   * S_div  + w_vf    * S_vf)
    return F

# ---------------- moves (v4) + simulated annealing (anchor-safe) ----------------

def get_block_indices_v4(jc, ic, b, ny, nx):
    j0 = max(0, jc - b//2); j1 = min(ny, jc + b//2 + 1)
    i0 = max(0, ic - b//2); i1 = min(nx, ic + b//2 + 1)
    idxs = []
    for j in range(j0, j1):
        for i in range(i0, i1):
            idxs.append(j * nx + i)
    return np.array(idxs, dtype=int)

def generate_candidate_moves_v4(grid, n_moves_pixel=30, n_moves_block=20, block_sizes=(3,5), rng=None):
    if rng is None:
        rng = np.random.default_rng()
    ny, nx = grid.shape
    gflat = grid.ravel()
    ones_idx  = np.where(gflat == 1)[0]
    zeros_idx = np.where(gflat == 0)[0]
    moves = []
    rng.shuffle(ones_idx); rng.shuffle(zeros_idx)
    n_pix = min(n_moves_pixel, len(ones_idx), len(zeros_idx))
    for k in range(n_pix):
        moves.append(('swap_pixels', (int(ones_idx[k]), int(zeros_idx[k]))))
    for _ in range(n_moves_block):
        b = rng.choice(block_sizes)
        ja = rng.integers(0, ny); ia = rng.integers(0, nx)
        jb = rng.integers(0, ny); ib = rng.integers(0, nx)
        moves.append((
            'swap_blocks',
            (get_block_indices_v4(ja, ia, b, ny, nx),
             get_block_indices_v4(jb, ib, b, ny, nx))
        ))
    return moves

def apply_move_v4_anchor_safe(grid, move, anchor_mask):
    """Apply a move; reject it (return None) if it switches off an anchor cell."""
    ny, nx = grid.shape
    gflat = grid.ravel().copy()
    a_flat = anchor_mask.ravel()
    mtype, payload = move
    if mtype == 'swap_pixels':
        i1, i0 = payload
        # swap a 1 and a 0
        gi1, gi0 = gflat[i1], gflat[i0]
        gflat[i1], gflat[i0] = gi0, gi1
    elif mtype == 'swap_blocks':
        coordsA, coordsB = payload
        valsA = gflat[coordsA].copy()
        valsB = gflat[coordsB].copy()
        common = min(len(coordsA), len(coordsB))
        gflat[coordsA[:common]] = valsB[:common]
        gflat[coordsB[:common]] = valsA[:common]
    g_new = gflat.reshape(ny, nx)
    # anchor: every anchor cell must stay 1
    if np.any((a_flat == 1) & (gflat == 0)):
        return None  # reject
    return g_new

def update_archive_v4(archive, grid_new, max_size=20):
    if archive is None:
        return [grid_new.copy()]
    archive = list(archive)
    if len(archive) < max_size:
        archive.append(grid_new.copy())
    else:
        archive[0] = grid_new.copy()
    return archive



def connectivity_aware_mutation_v4_anchor(
    grid_init, grid_orig, x, y, anchor_mask, rng,
    vf_target=0.4, max_iter=2000, T0=1.0, alpha=0.995, T_min=1e-3, no_improve_limit=500,
    w_conn=1.0, w_perc=2.0, w_iso=1.0, w_perim=0.2, w_repr=1.0, w_div=0.5, w_vf=1.0
):
    ny, nx = grid_init.shape
    grid = grid_init.copy().astype(np.uint8)
    archive = []
    F = fitness_v3(grid, grid_orig, x, y, archive=None, vf_target=vf_target,
                   w_conn=w_conn, w_perc=w_perc, w_iso=w_iso, w_perim=w_perim,
                   w_repr=w_repr, w_div=w_div, w_vf=w_vf)
    best_grid = grid.copy(); best_F = F
    T = T0; it = 0; it_no_improve = 0

    while it < max_iter and T > T_min:
        moves = generate_candidate_moves_v4(grid, rng=rng)
        deltas = []
        grids_new = []
        for m in moves:
            g_new = apply_move_v4_anchor_safe(grid, m, anchor_mask)
            if g_new is None:
                deltas.append(-np.inf)
                grids_new.append(None)
                continue
            F_new = fitness_v3(g_new, grid_orig, x, y, archive=archive, vf_target=vf_target,
                               w_conn=w_conn, w_perc=w_perc, w_iso=w_iso, w_perim=w_perim,
                               w_repr=w_repr, w_div=w_div, w_vf=w_vf)
            deltas.append(F_new - F)
            grids_new.append((g_new, F_new))
        deltas = np.array(deltas, dtype=float)
        valid = np.isfinite(deltas)
        if not np.any(valid):
            # no valid move (all blocked by the anchor): small random kick outside the anchor
            g_flat = grid.ravel().copy()
            idx_free = np.where(anchor_mask.ravel() == 0)[0]
            if idx_free.size > 0:
                n_flip = max(1, int(0.02 * idx_free.size))
                flip = rng.choice(idx_free, size=n_flip, replace=False)
                g_flat[flip] = 1 - g_flat[flip]
                grid = g_flat.reshape(grid.shape)
            it += 1
            continue

        d = deltas[valid]
        # numerically stable softmax
        shift = d / max(T, 1e-6)
        shift -= np.max(shift)
        p = np.exp(shift)
        p /= p.sum() if p.sum() != 0 else 1.0
        idx_valid = np.where(valid)[0]
        choose = rng.choice(idx_valid, p=p)
        g_candidate, F_candidate = grids_new[choose]
        delta = deltas[choose]

        if (delta >= 0) or (rng.random() < np.exp(delta / max(T, 1e-6))):
            grid = g_candidate
            F = F_candidate
            if F > best_F:
                best_F = F
                best_grid = grid.copy()
                archive = update_archive_v4(archive, best_grid)
                it_no_improve = 0
            else:
                it_no_improve += 1
        else:
            it_no_improve += 1

        # escape from stagnation
        if it_no_improve >= no_improve_limit:
            g_flat = best_grid.ravel().copy()
            idx_free = np.where(anchor_mask.ravel() == 0)[0]
            if idx_free.size > 0:
                n_flip = max(1, int(0.05 * idx_free.size))
                flip = rng.choice(idx_free, size=n_flip, replace=False)
                g_flat[flip] = 1 - g_flat[flip]
                grid = g_flat.reshape(grid.shape)
                F = fitness_v3(grid, grid_orig, x, y, archive=archive, vf_target=vf_target,
                               w_conn=w_conn, w_perc=w_perc, w_iso=w_iso, w_perim=w_perim,
                               w_repr=w_repr, w_div=w_div, w_vf=w_vf)
                it_no_improve = 0
                T = max(T, T0 * 0.5)

        T *= alpha
        it += 1

    return best_grid, best_F

# ============================================================
# Configuration and generator (same interface as the batch script expects)
# ============================================================

class GeneratorConfig:
    def __init__(self,
                 N=80,
                 phi_target=0.40,
                 phi_tol=0.01,
                 K_max=25,                      # batch compatibility
                 min_feature=2,
                 use_symmetry=False,
                 require_LR_path=False,
                 random_seed=None,
                 shape_prob_alpha=(1.0,1.0,1.0),

                 # --- base data ---
                 # Base file: "" -> searched in the cwd, then TOPO_BASE_FILE.
                 base_file="",

                 # --- geometric randomisation ---
                 deg_range=(-45.0, 45.0),       # rotation angle range, degrees
                 shift_px_range=(-8, 8),        # shift in pixels (roll)

                 # --- simulated-annealing engine (v4) ---
                 use_v4_engine=True,
                 T0=1.0, alpha=0.995, T_min=1e-3, max_iter_sa=50, no_improve_limit=10,
                 w_conn=1.0, w_perc=2.0, w_iso=1.0, w_perim=0.2, w_repr=1.0, w_div=0.5, w_vf=1.0,

                 # --- anchor (heat-sink contact) ---
                 anchor_x_max=0.02,             # x in [0, anchor_x_max]
                 anchor_y_range=(0.40, 0.60),   # y in [y0, y1]
                 enforce_anchor=True,

                 # --- post-processing ---
                 pp_radius=1, pp_pthr=0.6, pp_iters=2
                 ):
        if random_seed is None:
            random_seed = (int(time.time()*1e6) ^ np.random.randint(0, 1_000_000)) & 0xFFFFFFFF

        self.N = int(N)
        self.phi_target = float(phi_target)
        self.phi_tol = float(phi_tol)
        self.K_max = int(K_max)
        self.min_feature = int(min_feature)
        self.use_symmetry = bool(use_symmetry)
        self.require_LR_path = bool(require_LR_path)
        self.random_seed = int(random_seed)
        self.shape_prob_alpha = np.array(shape_prob_alpha, dtype=float)

        self.base_file = str(base_file)
        self.deg_range = tuple(map(float, deg_range))
        self.shift_px_range = tuple(map(int, shift_px_range))

        self.use_v4_engine = bool(use_v4_engine)
        self.T0 = float(T0); self.alpha = float(alpha); self.T_min = float(T_min)
        self.max_iter_sa = int(max_iter_sa); self.no_improve_limit = int(no_improve_limit)
        self.w_conn = float(w_conn); self.w_perc = float(w_perc); self.w_iso = float(w_iso)
        self.w_perim = float(w_perim); self.w_repr = float(w_repr); self.w_div = float(w_div); self.w_vf = float(w_vf)

        self.anchor_x_max = float(anchor_x_max)
        self.anchor_y_range = tuple(map(float, anchor_y_range))
        self.enforce_anchor = bool(enforce_anchor)

        self.pp_radius = int(pp_radius)
        self.pp_pthr = float(pp_pthr)
        self.pp_iters = int(pp_iters)

class StructuredGeometryGenerator:
    def __init__(self, config: GeneratorConfig):
        self.cfg = config
        self.rng = np.random.default_rng(self.cfg.random_seed)
        self.base_path = self._resolve_base_path()
        base_grid, xs, ys = load_grid_from_triplets(self.base_path)
        self.grid_base, self.xs, self.ys = remesh_grid_to_N(base_grid, xs, ys, N=self.cfg.N)

    def _resolve_base_path(self):
        candidates = []
        if self.cfg.base_file: candidates.append(self.cfg.base_file)
        candidates.append(os.path.join(os.getcwd(), "TopoData_processed.txt"))
        env_path = os.environ.get("TOPO_BASE_FILE", "").strip()
        if env_path: candidates.append(env_path)
        for p in candidates:
            if os.path.isfile(p):
                return p
        raise FileNotFoundError(
            "'TopoData_processed.txt' not found. Set 'topo_base_file' in "
            "configs/paths.yaml, define TOPO_BASE_FILE, or place the file in "
            "the working directory."
        )

    def _random_rotate(self, grid):
        deg = self.rng.uniform(self.cfg.deg_range[0], self.cfg.deg_range[1])
        g = nd_rotate(grid, angle=deg, reshape=False, order=0, mode='constant', cval=0)
        return g.astype(np.uint8)

    def _random_shift(self, grid):
        dy = self.rng.integers(self.cfg.shift_px_range[0], self.cfg.shift_px_range[1] + 1)
        dx = self.rng.integers(self.cfg.shift_px_range[0], self.cfg.shift_px_range[1] + 1)
        g = np.roll(grid, shift=dy, axis=0)
        g = np.roll(g,     shift=dx, axis=1)
        return g.astype(np.uint8)

    def _anchor_mask(self):
        xs, ys = self.xs, self.ys
        X, Y = np.meshgrid(xs, ys, indexing='xy')
        y0, y1 = self.cfg.anchor_y_range
        anchor = (X >= 0.0) & (X <= self.cfg.anchor_x_max) & (Y >= y0) & (Y <= y1)
        return anchor.astype(np.uint8)

    # ------------------ API batch ------------------

    def export_comsol_txt(self, filename):
        N = self.cfg.N
        dx = 1.0 / (N - 1)
        with open(filename, "w") as f:
            for j in range(N):
                for i in range(N):
                    f.write(f"{i*dx:.6f} {j*dx:.6f} {int(self.mask[j,i]):.6f}\n")

    def run(self):
        # 1) base -> rotation + shift
        g0 = self.grid_base.copy()
        g0 = self._random_rotate(g0)
        g0 = self._random_shift(g0)

        # 2) force the anchor
        anchor = self._anchor_mask()
        g0[anchor == 1] = 1

        # 3) flat x, y coordinates for the representativity term
        X, Y = np.meshgrid(self.xs, self.ys, indexing='xy')
        x_flat = X.ravel(); y_flat = Y.ravel()

        # 4) simulated annealing on g0 (optional); representativity is measured
        #    against g0, the rotated and shifted base
        if self.cfg.use_v4_engine and self.cfg.max_iter_sa > 0:
            g_best, _F = connectivity_aware_mutation_v4_anchor(
                grid_init=g0, grid_orig=g0, x=x_flat, y=y_flat, anchor_mask=anchor, rng=self.rng,
                vf_target=self.cfg.phi_target, max_iter=self.cfg.max_iter_sa,
                T0=self.cfg.T0, alpha=self.cfg.alpha, T_min=self.cfg.T_min, no_improve_limit=self.cfg.no_improve_limit,
                w_conn=self.cfg.w_conn, w_perc=self.cfg.w_perc, w_iso=self.cfg.w_iso, w_perim=self.cfg.w_perim,
                w_repr=self.cfg.w_repr, w_div=self.cfg.w_div, w_vf=self.cfg.w_vf
            )
        else:
            g_best = g0

        # 5) fine adjustment of phi (anchor kept) + post-processing
        g_best = adjust_phi_with_anchor(g_best, self.cfg.phi_target, anchor, self.rng)
        if self.cfg.pp_iters > 0:
            g_best = postprocess_majority(g_best, radius=self.cfg.pp_radius, p_thr=self.cfg.pp_pthr, n_iter=self.cfg.pp_iters)

        self.mask = (g_best != 0).astype(np.uint8)
        return self.mask