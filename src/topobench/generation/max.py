"""Family "max": topology-optimized geometry with random rotation and shift.

The topology-optimized base layout (``TopoData_processed.txt``) is rotated by a
random angle in [-45, 45] degrees and rolled by a random shift in [-8, 8]
pixels in x and y; a fixed anchor band at the left edge (heat sink contact) is
forced to be conductive, the volume fraction is adjusted to the target, and the
result is smoothed by majority vote.

Originally ``randomiser_generator_max.py`` (notebook Data_max).
Code unchanged except that the hard-coded Windows path of the base file is
replaced by ``base_file=""``: the file is then found through the environment
variable TOPO_BASE_FILE (set by scripts/01_generate.py from paths.yaml), which
was already one of the original search locations.
"""

import os
import time
import numpy as np
from scipy.ndimage import rotate as nd_rotate

from .base_geometry import (
    load_grid_from_triplets, remesh_grid_to_N, count_neighbors_4,
    adjust_phi_with_anchor, postprocess_majority,
)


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

                 # --- base data and randomisation ---
                 # Base file: "" -> searched in the cwd, then TOPO_BASE_FILE.
                 base_file="",
                 deg_range=(-45.0, 45.0),       # rotation angle range (uniform), degrees
                 shift_px_range=(-8, 8),        # random shift (dx, dy) in pixels (wrap-around)

                 # --- anchor (heat-sink contact) ---
                 anchor_x_max=0.02,             # vertical band: x in [0, anchor_x_max]
                 anchor_y_range=(0.40, 0.60),   # y in [y0, y1]
                 enforce_anchor=True,

                 # --- light post-processing ---
                 pp_radius=1, pp_pthr=0.6, pp_iters=2
                 ):
        if random_seed is None:
            random_seed = (int(time.time()*1e6) ^ np.random.randint(0, 1_000_000)) & 0xFFFFFFFF

        # basic
        self.N = int(N)
        self.phi_target = float(phi_target)
        self.phi_tol = float(phi_tol)
        self.K_max = int(K_max)
        self.min_feature = int(min_feature)
        self.use_symmetry = bool(use_symmetry)
        self.require_LR_path = bool(require_LR_path)
        self.random_seed = int(random_seed)
        self.shape_prob_alpha = np.array(shape_prob_alpha, dtype=float)

        # data / randomisation
        self.base_file = str(base_file)
        self.deg_range = tuple(map(float, deg_range))
        self.shift_px_range = tuple(map(int, shift_px_range))

        # anchor
        self.anchor_x_max = float(anchor_x_max)
        self.anchor_y_range = tuple(map(float, anchor_y_range))
        self.enforce_anchor = bool(enforce_anchor)

        # post-processing
        self.pp_radius = int(pp_radius)
        self.pp_pthr = float(pp_pthr)
        self.pp_iters = int(pp_iters)


class StructuredGeometryGenerator:
    def __init__(self, config: GeneratorConfig):
        self.cfg = config
        self.rng = np.random.default_rng(self.cfg.random_seed)

        # 1) locate the base file
        self.base_path = self._resolve_base_path()

        # 2) load the base triplets -> grid
        base_grid, xs, ys = load_grid_from_triplets(self.base_path)
        # 3) map to N x N if needed
        self.grid_base, self.xs, self.ys = remesh_grid_to_N(base_grid, xs, ys, N=self.cfg.N)

    def _resolve_base_path(self):
        """Search order for TopoData_processed.txt:
        1) self.cfg.base_file (if not empty)
        2) ./TopoData_processed.txt in the working directory
        3) environment variable TOPO_BASE_FILE
        """
        candidates = []

        # 1) explicit path
        if self.cfg.base_file:
            candidates.append(self.cfg.base_file)

        # 2) file in the working directory
        candidates.append(os.path.join(os.getcwd(), "TopoData_processed.txt"))

        # 3) environment variable
        env_path = os.environ.get("TOPO_BASE_FILE", "").strip()
        if env_path:
            candidates.append(env_path)

        for p in candidates:
            if os.path.isfile(p):
                return p

        raise FileNotFoundError(
            "'TopoData_processed.txt' not found. Set 'topo_base_file' in "
            "configs/paths.yaml, define TOPO_BASE_FILE, or place the file in "
            "the working directory."
        )

    # ------------------ randomisation ------------------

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

    # ------------------ batch API ------------------

    def export_comsol_txt(self, filename):
        """Write the mask as triplets x y v in [0, 1] x [0, 1], v in {0, 1}."""
        N = self.cfg.N
        dx = 1.0 / (N - 1)
        with open(filename, "w") as f:
            for j in range(N):
                for i in range(N):
                    f.write(f"{i*dx:.6f} {j*dx:.6f} {int(self.mask[j,i]):.6f}\n")

    def run(self):
        # 1) start from the base, rotate and shift
        g = self.grid_base.copy()
        g = self._random_rotate(g)
        g = self._random_shift(g)

        # 2) force the anchor
        if self.cfg.enforce_anchor:
            anchor = self._anchor_mask()
            g[anchor == 1] = 1
        else:
            anchor = np.zeros_like(g, dtype=np.uint8)

        # 3) adjust phi to the target
        g = adjust_phi_with_anchor(g, self.cfg.phi_target, anchor, self.rng)

        # 4) light post-processing (optional)
        if self.cfg.pp_iters > 0:
            g = postprocess_majority(g, radius=self.cfg.pp_radius, p_thr=self.cfg.pp_pthr, n_iter=self.cfg.pp_iters)

        self.mask = (g != 0).astype(np.uint8)
        return self.mask
