"""Family "solids": overlapping geometric inclusions.

Three random seed circles are placed (overlap allowed); circles, squares and
triangles are then attached at the boundary of the current structure, and a
new shape is kept only if it overlaps the existing structure, until the target
volume fraction is reached.

Originally ``randomiser_generator.py`` in notebook Data_solids. That notebook
writes two versions of this file; the FIRST version (multi-seed, this file) is
the one that reproduces the released dataset exactly (checked on samples 001
and 002 of resultados_original/V_solidos_2026-02-24_11-05-17). The second
version (single centred seed) is kept only in the archived notebook.
Code unchanged; comments translated to English.
"""

import numpy as np
import time
from scipy.ndimage import binary_dilation

class GeneratorConfig:
    def __init__(self,
                 N=80,
                 phi_target=0.40,
                 phi_tol=0.01,
                 K_max=25,
                 min_feature=2,
                 use_symmetry=False,
                 require_LR_path=False,
                 random_seed=None,
                 shape_prob_alpha=(1.0, 1.0, 1.0),
                 # --- initial seed shapes (not centred by default) ---
                 seed_mode="multi",            # "center" | "random" | "multi"
                 n_seeds=3,                    # if seed_mode == "multi"
                 seed_scale_range=(0.08, 0.14),# seed sizes (sx, sy)
                 domain_margin=0.0             # margin from the border (0..0.5)
                 ):
        """
        Parameters
        ----------
        N : int
            Grid size (N x N).
        phi_target : float
            Target wall (material) fraction.
        phi_tol : float
            Tolerance for phi.
        K_max : int
            Max number of shapes to attempt adding.
        min_feature : int
            Placeholder for future min-feature-size logic.
        use_symmetry : bool
            Placeholder for future symmetry logic.
        require_LR_path : bool
            Placeholder for future percolation constraint.
        random_seed : int or None
            If None -> randomize each run using time + OS entropy.
            If int  -> deterministic / reproducible.
        shape_prob_alpha : tuple
            Parameters of Dirichlet for shape probabilities (circle, square, triangle).

        seed_mode : str
            "center" -> one centred seed
            "random" -> one random seed
            "multi"  -> several random seeds (DEFAULT)
        n_seeds : int
            Number of seeds if seed_mode == "multi".
        seed_scale_range : (float, float)
            Size range (sx, sy) of the seed circles, in [0, 0.5].
        domain_margin : float
            Centres are sampled in [m, 1-m] (0 <= m < 0.5). DEFAULT: 0.0
        """
        # ---- Seed handling (randomize by default) ----
        if random_seed is None:
            # Mix time and OS entropy for a different seed each run
            # Ensure seed is within 32-bit unsigned integer range for numpy.random.seed
            random_seed = (int(time.time() * 1e6) ^ np.random.randint(0, 1_000_000)) & 0xFFFFFFFF
        self.random_seed = int(random_seed)

        # ---- Core parameters ----
        self.N = int(N)
        self.phi_target = float(phi_target)
        self.phi_tol = float(phi_tol)
        self.K_max = int(K_max)
        self.min_feature = int(min_feature)
        self.use_symmetry = bool(use_symmetry)
        self.require_LR_path = bool(require_LR_path)

        # ---- Shape probability Dirichlet parameters ----
        # alpha_circle, alpha_square, alpha_triangle
        self.shape_prob_alpha = np.array(shape_prob_alpha, dtype=float)

        # ---- Initial seeds (not centred by default) ----
        self.seed_mode = str(seed_mode).lower()
        if self.seed_mode not in ("center", "random", "multi"):
            raise ValueError(f"Invalid seed_mode: {seed_mode}. Use 'center', 'random' or 'multi'.")

        self.n_seeds = int(n_seeds)
        if self.seed_mode == "multi" and self.n_seeds < 1:
            raise ValueError("n_seeds must be >= 1 for seed_mode='multi'.")

        self.seed_scale_range = tuple(seed_scale_range)
        if not (len(self.seed_scale_range) == 2 and 0 < self.seed_scale_range[0] <= self.seed_scale_range[1] <= 0.5):
            raise ValueError("seed_scale_range must be (a, b) with 0 < a <= b <= 0.5")

        self.domain_margin = float(domain_margin)
        if not (0.0 <= self.domain_margin < 0.5):
            raise ValueError("domain_margin must be in [0, 0.5).")


class ShapeLibrary:

    @staticmethod
    def circle(params, X, Y):
        # params: (cx, cy, sx, sy)
        cx, cy, sx, sy = params
        return ((X - cx)**2) / sx**2 + ((Y - cy)**2) / sy**2 <= 1.0

    @staticmethod
    def square(params, X, Y):
        # params: (cx, cy, sx, sy, theta)
        cx, cy, sx, sy, th = params
        xr =  (X - cx)*np.cos(th) + (Y - cy)*np.sin(th)
        yr = -(X - cx)*np.sin(th) + (Y - cy)*np.cos(th)
        return (np.abs(xr) <= sx) & (np.abs(yr) <= sy)

    @staticmethod
    def triangle(params, X, Y):
        # params: (cx, cy, scale, theta)
        cx, cy, S, th = params
        # canonical triangle in local coords
        V = np.array([[0, 1], [-1, -1], [1, -1]], dtype=float) * S

        # rotation
        R = np.array([[np.cos(th), -np.sin(th)],
                      [np.sin(th),  np.cos(th)]])
        V = (R @ V.T).T

        # translate to center
        V[:, 0] += cx
        V[:, 1] += cy

        # barycentric method
        def sign(P, A, B):
            return (P[..., 0] - B[0]) * (A[1] - B[1]) - (A[0] - B[0]) * (P[..., 1] - B[1])

        P = np.stack([X, Y], axis=-1)
        b1 = sign(P, V[0], V[1]) < 0
        b2 = sign(P, V[1], V[2]) < 0
        b3 = sign(P, V[2], V[0]) < 0

        return (b1 == b2) & (b2 == b3)


class ShapeInstance:
    def __init__(self, shape_type, params):
        """
        shape_type : str
            "circle", "square", or "triangle"
        params : tuple
            Parameters consistent with ShapeLibrary functions.
        """
        self.shape_type = shape_type
        self.params = params

    def rasterize(self, grid):
        X, Y = grid
        if self.shape_type == "circle":
            return ShapeLibrary.circle(self.params, X, Y)
        elif self.shape_type == "square":
            return ShapeLibrary.square(self.params, X, Y)
        elif self.shape_type == "triangle":
            return ShapeLibrary.triangle(self.params, X, Y)
        else:
            raise ValueError(f"Unknown shape_type: {self.shape_type}")


class ConnectivityController:

    @staticmethod
    def get_boundary_pixels(mask):
        """
        Boundary = pixels adjacent (8-neighborhood) to the current mask.
        """
        dil = binary_dilation(mask)
        return dil & (~mask)

    @staticmethod
    def enforce_overlap(existing_mask, candidate_mask):
        """
        Require at least one overlapping pixel between existing component and new shape.
        """
        return np.any(existing_mask & candidate_mask)


class WallFractionController:

    @staticmethod
    def compute_phi(mask):
        return np.mean(mask)


class StructuredGeometryGenerator:

    def __init__(self, config: GeneratorConfig):
        self.cfg = config
        # Seed NumPy RNG
        np.random.seed(self.cfg.random_seed)

        # Grid and mask
        self.mask = np.zeros((self.cfg.N, self.cfg.N), dtype=np.uint8)
        xs = np.linspace(0.0, 1.0, self.cfg.N)
        ys = np.linspace(0.0, 1.0, self.cfg.N)
        self.grid = np.meshgrid(xs, ys, indexing="xy")

        # List of shapes for possible future export/inspection
        self.shapes = []

        # ---- Randomize shape probabilities for this run ----
        # Dirichlet over [circle, square, triangle]
        alpha = self.cfg.shape_prob_alpha
        self.shape_probs = np.random.dirichlet(alpha)
        # map: index 0->circle, 1->square, 2->triangle
        self.shape_types = np.array(["circle", "square", "triangle"])

    # --------------------------------------------------------
    # Centre sampling with margin
    # --------------------------------------------------------
    def _rand_center(self):
        m = self.cfg.domain_margin
        if m <= 0.0:
            return np.random.uniform(0.0, 1.0), np.random.uniform(0.0, 1.0)
        return (np.random.uniform(m, 1.0 - m), np.random.uniform(m, 1.0 - m))

    # --------------------------------------------------------
    # Initialisation: seed shapes according to seed_mode
    # --------------------------------------------------------

    def place_seed_shapes(self):
        """
        Initialise the mask according to self.cfg.seed_mode:
          - "center": one centred seed
          - "random": one random seed
          - "multi" : several random seeds (DEFAULT)
        Seeds are circles with radii (sx, sy) in seed_scale_range.
        Unlike "islands", seeds may overlap.
        """
        a, b = self.cfg.seed_scale_range

        if self.cfg.seed_mode == "center":
            # centred seed
            sx = np.random.uniform(a, b)
            sy = np.random.uniform(a, b)
            params = (0.5, 0.5, sx, sy)
            S = ShapeInstance("circle", params)
            R = S.rasterize(self.grid)
            self.mask |= R
            self.shapes.append(S)

        elif self.cfg.seed_mode == "random":
            # one random seed (optional margin)
            cx, cy = self._rand_center()
            sx = np.random.uniform(a, b)
            sy = np.random.uniform(a, b)
            S = ShapeInstance("circle", (cx, cy, sx, sy))
            R = S.rasterize(self.grid)
            self.mask |= R
            self.shapes.append(S)

        elif self.cfg.seed_mode == "multi":
            # several random seeds (DEFAULT)
            for _ in range(self.cfg.n_seeds):
                cx, cy = self._rand_center()
                sx = np.random.uniform(a, b)
                sy = np.random.uniform(a, b)
                S = ShapeInstance("circle", (cx, cy, sx, sy))
                R = S.rasterize(self.grid)
                self.mask |= R
                self.shapes.append(S)
        else:
            raise ValueError(f"Unknown seed_mode: {self.cfg.seed_mode}")

    # --------------------------------------------------------
    # Shape sampling helpers
    # --------------------------------------------------------

    def sample_shape_type(self):
        """
        Sample a shape type according to run-specific probabilities.
        """
        idx = np.random.choice(len(self.shape_types), p=self.shape_probs)
        return self.shape_types[idx]

    def sample_new_shape_params(self):
        """
        Sample a new shape type and parameters such that:
        - Center is chosen near current boundary.
        - Scales and angle are randomized in reasonable ranges.
        """
        shape_type = self.sample_shape_type()

        # --- choose center from current boundary ---
        boundary = ConnectivityController.get_boundary_pixels(self.mask)
        by, bx = np.where(boundary)

        # If no boundary (degenerate), fall back to a uniform centre
        if len(bx) == 0:
            cx, cy = self._rand_center()
        else:
            idx = np.random.randint(len(bx))
            cx = bx[idx] / (self.cfg.N - 1)
            cy = by[idx] / (self.cfg.N - 1)

        # --- scale sampling ---
        sx = np.random.uniform(0.05, 0.18)
        sy = np.random.uniform(0.05, 0.18)
        theta = np.random.uniform(0, 2*np.pi)

        if shape_type == "circle":
            return ShapeInstance("circle", (cx, cy, sx, sy))

        elif shape_type == "square":
            return ShapeInstance("square", (cx, cy, sx, sy, theta))

        elif shape_type == "triangle":
            # Use symmetric scale, center is already (cx, cy)
            S = np.random.uniform(0.07, 0.20)
            return ShapeInstance("triangle", (cx, cy, S, theta))

        else:
            raise ValueError(f"Unknown shape_type: {shape_type}")

    def grow_until_phi(self):
        """
        Incrementally attach shapes until target phi is reached or K_max shapes are tried.
        Connectivity is enforced by overlap.
        """
        for _ in range(self.cfg.K_max):
            phi = WallFractionController.compute_phi(self.mask)
            if phi >= self.cfg.phi_target - self.cfg.phi_tol:
                break

            S = self.sample_new_shape_params()
            R = S.rasterize(self.grid)

            # enforce connectivity: shape must overlap existing mask
            if ConnectivityController.enforce_overlap(self.mask, R):
                self.mask |= R
                self.shapes.append(S)

    # --------------------------------------------------------
    # COMSOL EXPORT (x y v triplets)
    # --------------------------------------------------------

    def export_comsol_txt(self, filename):
        """
        Export mask to COMSOL-style triplet format:
        c1 c2 c3
        with c1, c2 in [0,1] and c3 is 0 or 1.

        Loop order: y (rows) outer, x (cols) inner.
        """
        N = self.cfg.N
        dx = 1.0 / (N - 1)

        with open(filename, "w") as f:
            for j in range(N):          # y index
                for i in range(N):      # x index
                    c1 = i * dx
                    c2 = j * dx
                    c3 = int(self.mask[j, i])
                    f.write(f"{c1:.6f} {c2:.6f} {c3:.6f}\n")

    # --------------------------------------------------------
    # Runner
    # --------------------------------------------------------

    def run(self):
        self.place_seed_shapes()
        self.grow_until_phi()
        return self.mask