"""Family "islands": separated geometric inclusions.

Circles, squares and triangles are placed one by one, each at least
``min_gap_pixels`` cells away from the inclusions already placed (no overlap),
until the target volume fraction is reached.

Originally ``randomiser_generator_islands.py`` (notebook Data_islands).
Code unchanged; comments translated to English.
"""

import numpy as np
from scipy.ndimage import binary_dilation
import time


# ============================================================
# 1. CONFIGURATION OBJECT
# ============================================================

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
                 # --- islands / spacing ---
                 min_gap_pixels=4,         # minimum distance between islands (cells)
                 seed_mode="multi",        # "center" | "random" | "multi"
                 n_seeds=3,                # number of seed shapes if seed_mode == "multi"
                 seed_scale_range=(0.08, 0.14),  # size range of the seed shapes
                 domain_margin=0.05        # keeps shapes away from the border
                 ):
        """
        Parameters
        ----------
        N : int
            Grid size (N x N).
        phi_target : float
            Target conductive (material) fraction.
        phi_tol : float
            Tolerance on phi.
        K_max : int
            Maximum number of shapes to try to add.
        min_feature, use_symmetry, require_LR_path :
            Placeholders, not used.
        random_seed : int or None
            None -> random; int -> reproducible.
        shape_prob_alpha : tuple
            Dirichlet parameters for (circle, square, triangle).
        min_gap_pixels : int
            Minimum distance (cells) between islands.
        seed_mode : str
            "center" (one centred seed), "random" (one random seed),
            "multi" (several random seeds). Default "multi".
        n_seeds : int
            Number of seeds if seed_mode == "multi" (>= 1).
        seed_scale_range : (float, float)
            Size range (sx, sy) of the seed shapes, in [0, 1] units.
        domain_margin : float
            Margin of the [0, 1] domain when sampling centres.
        """
        # ---- Seed handling (random by default) ----
        if random_seed is None:
            # mix time and OS entropy: a different 32-bit seed each call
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
        self.shape_prob_alpha = np.array(shape_prob_alpha, dtype=float)

        # ---- Islands / spacing parameters ----
        if int(min_gap_pixels) < 0:
            raise ValueError("min_gap_pixels must be >= 0")
        self.min_gap_pixels = int(min_gap_pixels)

        self.seed_mode = str(seed_mode).lower()
        if self.seed_mode not in ("center", "random", "multi"):
            raise ValueError("Invalid seed_mode. Use 'center', 'random' or 'multi'.")

        self.n_seeds = int(n_seeds)
        if self.seed_mode == "multi" and self.n_seeds < 1:
            raise ValueError("n_seeds must be >= 1 when seed_mode='multi'.")

        a, b = seed_scale_range
        if not (0.0 < a <= b <= 0.5):
            raise ValueError("seed_scale_range must satisfy 0 < a <= b <= 0.5")
        self.seed_scale_range = (float(a), float(b))

        self.domain_margin = float(domain_margin)
        if not (0.0 <= self.domain_margin < 0.5):
            raise ValueError("domain_margin must be in [0, 0.5).")


# ============================================================
# 2. SHAPE LIBRARY
# ============================================================

class ShapeLibrary:

    @staticmethod
    def circle(params, X, Y):
        # params: (cx, cy, sx, sy)
        cx, cy, sx, sy = params
        return ((X - cx)**2) / (sx**2) + ((Y - cy)**2) / (sy**2) <= 1.0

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
        V = np.array([[0, 1], [-1, -1], [1, -1]], dtype=float) * S
        R = np.array([[np.cos(th), -np.sin(th)],
                      [np.sin(th),  np.cos(th)]])
        V = (R @ V.T).T
        V[:, 0] += cx
        V[:, 1] += cy

        def sign(P, A, B):
            return (P[..., 0] - B[0]) * (A[1] - B[1]) - (A[0] - B[0]) * (P[..., 1] - B[1])

        P = np.stack([X, Y], axis=-1)
        b1 = sign(P, V[0], V[1]) < 0
        b2 = sign(P, V[1], V[2]) < 0
        b3 = sign(P, V[2], V[0]) < 0

        return (b1 == b2) & (b2 == b3)


# ============================================================
# 3. SHAPE INSTANCE
# ============================================================

class ShapeInstance:
    def __init__(self, shape_type, params):
        """
        shape_type : "circle" | "square" | "triangle"
        params : tuple matching the ShapeLibrary function.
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


# ============================================================
# 4. CONNECTIVITY / SEPARATION CONTROLLER
# ============================================================

class ConnectivityController:

    @staticmethod
    def get_boundary_pixels(mask):
        """Pixels adjacent (8-neighbourhood) to the current mask.
        Not used for islands; kept for completeness."""
        dil = binary_dilation(mask)
        return dil & (~mask)

    @staticmethod
    def is_well_separated(existing_mask, candidate_mask, min_gap_pixels=3):
        """True if the candidate does NOT overlap the existing mask and lies at
        least ``min_gap_pixels`` cells away from it (checked by dilation)."""
        if np.any(existing_mask & candidate_mask):
            return False

        if np.any(existing_mask) and min_gap_pixels > 0:
            structure = np.ones((2 * min_gap_pixels + 1,
                                 2 * min_gap_pixels + 1), dtype=bool)
            expanded = binary_dilation(existing_mask, structure=structure)
            if np.any(expanded & candidate_mask):
                return False

        return True


# ============================================================
# 5. WALL FRACTION
# ============================================================

class WallFractionController:

    @staticmethod
    def compute_phi(mask):
        return np.mean(mask)


# ============================================================
# 6. MAIN GENERATOR
# ============================================================

class StructuredGeometryGenerator:

    def __init__(self, config: GeneratorConfig):
        self.cfg = config
        # Seed the NumPy RNG
        np.random.seed(self.cfg.random_seed)

        # Grid and mask
        self.mask = np.zeros((self.cfg.N, self.cfg.N), dtype=np.uint8)
        xs = np.linspace(0.0, 1.0, self.cfg.N)
        ys = np.linspace(0.0, 1.0, self.cfg.N)
        self.grid = np.meshgrid(xs, ys, indexing="xy")

        # Placed shapes
        self.shapes = []

        # Shape probabilities (random for each structure)
        alpha = self.cfg.shape_prob_alpha
        self.shape_probs = np.random.dirichlet(alpha)
        self.shape_types = np.array(["circle", "square", "triangle"])

    # --------------------------------------------------------
    # Initialisation (seed islands)
    # --------------------------------------------------------

    def _random_center(self):
        m = self.cfg.domain_margin
        return (np.random.uniform(m, 1.0 - m),
                np.random.uniform(m, 1.0 - m))

    def place_seed_shapes(self):
        """Place the seed shapes according to ``seed_mode``:
        "center" (one centred seed), "random" (one random seed) or
        "multi" (several separated random seeds). All respect min_gap_pixels.
        """
        a, b = self.cfg.seed_scale_range
        n0 = 1 if self.cfg.seed_mode in ("center", "random") else self.cfg.n_seeds

        attempts = 0
        added = 0
        max_attempts = 50 * n0  # bound to avoid infinite loops

        while added < n0 and attempts < max_attempts:
            attempts += 1

            if self.cfg.seed_mode == "center":
                cx, cy = 0.5, 0.5
            else:
                cx, cy = self._random_center()

            sx = np.random.uniform(a, b)
            sy = np.random.uniform(a, b)
            S = ShapeInstance("circle", (cx, cy, sx, sy))
            R = S.rasterize(self.grid)

            if ConnectivityController.is_well_separated(self.mask, R, self.cfg.min_gap_pixels):
                self.mask |= R
                self.shapes.append(S)
                added += 1

        # If no seed could be placed, force a centred one
        if added == 0:
            S = ShapeInstance("circle", (0.5, 0.5, a, a))
            R = S.rasterize(self.grid)
            self.mask |= R
            self.shapes.append(S)

    # --------------------------------------------------------
    # Shape sampling helpers
    # --------------------------------------------------------

    def sample_shape_type(self):
        idx = np.random.choice(len(self.shape_types), p=self.shape_probs)
        return self.shape_types[idx]

    def sample_new_shape_params(self, max_tries=60):
        """Random centre within the margin; up to ``max_tries`` attempts to
        respect the minimum separation. Returns the last attempt if none
        succeeds."""
        shape_type = self.sample_shape_type()
        last_S = None

        for _ in range(max_tries):
            cx, cy = self._random_center()
            sx = np.random.uniform(0.05, 0.18)
            sy = np.random.uniform(0.05, 0.18)
            theta = np.random.uniform(0, 2*np.pi)

            if shape_type == "circle":
                S = ShapeInstance("circle", (cx, cy, sx, sy))
            elif shape_type == "square":
                S = ShapeInstance("square", (cx, cy, sx, sy, theta))
            elif shape_type == "triangle":
                Sval = np.random.uniform(0.07, 0.20)
                S = ShapeInstance("triangle", (cx, cy, Sval, theta))
            else:
                raise ValueError(f"Unknown shape_type: {shape_type}")

            R = S.rasterize(self.grid)
            last_S = S

            if ConnectivityController.is_well_separated(self.mask, R, self.cfg.min_gap_pixels):
                return S

        # No well-separated position found: return the last attempt
        return last_S

    def grow_until_phi(self):
        """Add shapes until the target fraction is reached or K_max tries."""
        for _ in range(self.cfg.K_max):
            phi = WallFractionController.compute_phi(self.mask)
            if phi >= self.cfg.phi_target - self.cfg.phi_tol:
                break

            S = self.sample_new_shape_params()
            if S is None:
                continue

            R = S.rasterize(self.grid)
            self.mask |= R
            self.shapes.append(S)

    # --------------------------------------------------------
    # COMSOL EXPORT (x y v triplets)
    # --------------------------------------------------------

    def export_comsol_txt(self, filename):
        """Write the mask as triplets x y v: x, y in [0, 1], v in {0, 1}.
        Order: y outer loop, x inner loop."""
        N = self.cfg.N
        dx = 1.0 / (N - 1)

        with open(filename, "w") as f:
            for j in range(N):
                for i in range(N):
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
