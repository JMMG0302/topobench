"""Family "explosive": organic microstructures from a thresholded random field.

Several radial centres ("blasts": blob, ring or shard profiles) are mixed with
multi-scale Gaussian noise; the field is thresholded at the quantile that gives
the target volume fraction, a morphological opening separates the islands,
and the threshold is refined to recover the volume fraction.

Originally ``randomiser_generator_explosive.py`` (notebook Data_explosive).
Code unchanged; comments translated to English.
"""

import numpy as np
from scipy.ndimage import gaussian_filter, binary_opening
import time


# ============================================================
# 1. CONFIGURATION
# ============================================================

class GeneratorConfig:
    def __init__(self,
                 N=80,
                 phi_target=0.40,
                 phi_tol=0.01,
                 K_max=25,                       # accepted for compatibility with the batch script
                 random_seed=None,
                 # --- compatibility with the other generators ---
                 shape_prob_alpha=(1.0, 1.0, 1.0),  # NOT used here
                 # --- "explosive" controls ---
                 n_blasts=3,                  # number of radial centres ("blasts")
                 profile='mix',               # 'blob' | 'ring' | 'shards' | 'mix'
                 gamma=1.6,                   # radial decay exponent for 'blob'
                 ring_thickness=(0.03, 0.10), # ring width range for 'ring'
                 shards_harmonics=(3, 10),    # number of spikes k for 'shards'
                 shards_amp=(0.15, 0.50),     # angular modulation amplitude for 'shards'
                 noise_octaves=((1.5, 1.0), (3.0, 0.6), (6.0, 0.35)), # (sigma_px, weight)
                 turbulence=0.8,              # radial vs noise mix [0..1]
                 domain_margin=0.06,          # keeps centres away from the border
                 min_gap_pixels=2,            # minimum separation between islands
                 refinement_iters=3           # threshold refinements after opening
                 ):
        """Microstructures from radial fields + multi-scale noise.

        Main parameters
        ---------------
        n_blasts : number of radial centres
        profile : 'blob' (lobe), 'ring', 'shards' (spikes) or 'mix' (random)
        noise_octaves : list of (sigma_px, weight) forming the multi-scale noise
        turbulence : radial/noise mix (0 = radial only, 1 = noise only)
        min_gap_pixels : morphological opening that separates islands
        refinement_iters : threshold adjustments to recover phi after opening

        ``K_max`` and ``shape_prob_alpha`` are accepted so that all generators
        share the same signature; they do not affect this generator.
        """
        # seed
        if random_seed is None:
            random_seed = (int(time.time() * 1e6) ^ np.random.randint(0, 1_000_000)) & 0xFFFFFFFF
        self.random_seed = int(random_seed)

        # grid and volume fraction
        self.N = int(N)
        self.phi_target = float(phi_target)
        self.phi_tol = float(phi_tol)

        # batch compatibility
        self.K_max = int(K_max)
        self.shape_prob_alpha = np.array(shape_prob_alpha, dtype=float)

        # explosive controls
        self.n_blasts = int(n_blasts)
        self.profile = str(profile).lower()
        assert self.profile in ('blob', 'ring', 'shards', 'mix')

        self.gamma = float(gamma)
        self.ring_thickness = tuple(ring_thickness)
        self.shards_harmonics = tuple(shards_harmonics)
        self.shards_amp = tuple(shards_amp)

        # multi-scale noise: [(sigma_px, weight), ...]
        self.noise_octaves = tuple((float(s), float(w)) for (s, w) in noise_octaves)
        self.turbulence = float(turbulence)

        # domain and separation
        self.domain_margin = float(domain_margin)
        self.min_gap_pixels = int(min_gap_pixels)
        self.refinement_iters = int(refinement_iters)


# ============================================================
# 2. FIELD UTILITIES
# ============================================================

def _coords_grid(N):
    xs = np.linspace(0.0, 1.0, N)
    ys = np.linspace(0.0, 1.0, N)
    return np.meshgrid(xs, ys, indexing='xy')

def _random_center(margin):
    return (np.random.uniform(margin, 1.0 - margin),
            np.random.uniform(margin, 1.0 - margin))

def _radial_blob(X, Y, cx, cy, scale, gamma=1.6):
    r = np.hypot(X - cx, Y - cy)
    # e^{-(r/scale)^gamma}
    return np.exp(-np.power(r / (scale + 1e-12), gamma))

def _radial_ring(X, Y, cx, cy, r0, w):
    r = np.hypot(X - cx, Y - cy)
    # Gaussian ring: exp(-((r - r0)/w)^2)
    return np.exp(-np.square((r - r0) / (w + 1e-12)))

def _radial_shards(X, Y, cx, cy, scale, k, amp):
    # blob with angular modulation (spikes)
    r = np.hypot(X - cx, Y - cy)
    theta = np.arctan2(Y - cy, X - cx)
    mod = 1.0 + amp * np.cos(k * theta + np.random.uniform(0, 2*np.pi))
    base = np.exp(-np.power(r / (scale + 1e-12), 1.3))
    return np.clip(base * mod, 0.0, 1.0)

def _multi_scale_noise(N, octaves):
    # sum of Gaussian-smoothed white noise at several scales
    noise = np.zeros((N, N), dtype=float)
    for sigma_px, weight in octaves:
        z = np.random.normal(0.0, 1.0, size=(N, N))
        noise += weight * gaussian_filter(z, sigma=sigma_px, mode='reflect')
    # normalise to [0, 1]
    mn, mx = noise.min(), noise.max()
    if mx > mn:
        noise = (noise - mn) / (mx - mn)
    else:
        noise[:] = 0.5
    return noise


# ============================================================
# 3. MAIN GENERATOR
# ============================================================

class StructuredGeometryGenerator:

    def __init__(self, config: GeneratorConfig):
        self.cfg = config
        np.random.seed(self.cfg.random_seed)

        self.N = self.cfg.N
        self.X, self.Y = _coords_grid(self.N)

        # combined (real-valued) field and final mask
        self.field = np.zeros((self.N, self.N), dtype=float)
        self.mask = np.zeros((self.N, self.N), dtype=np.uint8)

    def _one_blast_field(self):
        # centre and base scale
        cx, cy = _random_center(self.cfg.domain_margin)
        # random scale ~ typical size of one blast
        scale = np.random.uniform(0.12, 0.30)

        # profile
        if self.cfg.profile == 'mix':
            profile = np.random.choice(['blob', 'ring', 'shards'], p=[0.45, 0.25, 0.30])
        else:
            profile = self.cfg.profile

        if profile == 'blob':
            radial = _radial_blob(self.X, self.Y, cx, cy, scale, self.cfg.gamma)

        elif profile == 'ring':
            r0 = np.random.uniform(0.10, 0.45)
            w  = np.random.uniform(*self.cfg.ring_thickness)
            radial = _radial_ring(self.X, self.Y, cx, cy, r0, w)

        elif profile == 'shards':
            k   = np.random.randint(self.cfg.shards_harmonics[0],
                                    self.cfg.shards_harmonics[1] + 1)
            amp = np.random.uniform(*self.cfg.shards_amp)
            radial = _radial_shards(self.X, self.Y, cx, cy, scale, k, amp)

        else:
            raise ValueError("Unknown profile")

        # multi-scale noise
        noise = _multi_scale_noise(self.N, self.cfg.noise_octaves)

        # radial / noise mix (turbulence in [0, 1])
        t = np.clip(self.cfg.turbulence, 0.0, 1.0)
        f = (1.0 - t) * radial + t * noise

        # small random contrast change per blast
        a = np.random.uniform(0.8, 1.2)
        b = np.random.uniform(-0.1, 0.1)
        f = np.clip(a * f + b, 0.0, 1.0)
        return f

    def _compose_field(self):
        # combine blasts with a pointwise maximum (keeps lobes / rings sharp)
        F = np.zeros_like(self.field)
        for _ in range(self.cfg.n_blasts):
            F = np.maximum(F, self._one_blast_field())

        # normalise to [0, 1]
        mn, mx = F.min(), F.max()
        if mx > mn:
            F = (F - mn) / (mx - mn)
        else:
            F[:] = 0.0
        self.field = F

    def _threshold_to_phi(self, target_phi):
        # global quantile threshold: approximately the target phi
        q = 1.0 - np.clip(target_phi, 0.0, 1.0)
        t = np.quantile(self.field, q)
        mask = (self.field >= t)
        return mask, t

    def _enforce_min_gap(self, mask):
        # morphological opening separates islands
        g = max(0, int(self.cfg.min_gap_pixels))
        if g == 0:
            return mask
        # square structuring element
        size = 2 * g + 1
        structure = np.ones((size, size), dtype=bool)
        opened = binary_opening(mask.astype(bool), structure=structure)
        return opened

    def _refine_after_opening(self, opened, base_threshold):
        """The opening lowers phi; shift the threshold to bring phi back
        within tolerance (at most ``refinement_iters`` rounds)."""
        target = self.cfg.phi_target
        tol = self.cfg.phi_tol
        t = base_threshold
        F = self.field

        best = opened
        best_phi = opened.mean()

        for _ in range(self.cfg.refinement_iters):
            # try a small threshold shift
            step = 0.05 * (F.max() - F.min() + 1e-6)
            for dt in (-step, 0.0, step):
                cand = (F >= (t - dt))
                cand = self._enforce_min_gap(cand)
                phi = cand.mean()
                # closer to the target?
                if abs(phi - target) < abs(best_phi - target):
                    best, best_phi, t = cand, phi, (t - dt)

            # stop once within tolerance
            if abs(best_phi - target) <= tol:
                break

        return best

    def run(self):
        # build the "explosive" field
        self._compose_field()

        # initial threshold for the target phi
        mask, thr = self._threshold_to_phi(self.cfg.phi_target)

        # separate islands by opening
        opened = self._enforce_min_gap(mask)

        # refine the threshold to recover phi (within tolerance)
        refined = self._refine_after_opening(opened, thr)

        self.mask = refined.astype(np.uint8)
        return self.mask

    # --------------------------------------------------------
    # COMSOL EXPORT (x y v triplets)
    # --------------------------------------------------------
    def export_comsol_txt(self, filename):
        N = self.N
        dx = 1.0 / (N - 1)
        with open(filename, "w") as f:
            for j in range(N):
                for i in range(N):
                    f.write(f"{i*dx:.6f} {j*dx:.6f} {int(self.mask[j,i]):.6f}\n")
