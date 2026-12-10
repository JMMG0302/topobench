"""ORIGINAL persistence image (notebook PI_IMG).

Reproduces the ``PI_npy/*.npy`` files (2 x 32 x 32). H0 checks all four
neighbours (correct); holes are labelled with 4-connectivity (Section 5.3:
8-connected), corrected in ``topobench.descriptors.pi_img``.
"""
import os
import numpy as np
from scipy.ndimage import distance_transform_cdt, label

# ============================================
# CONFIGURATION
# ============================================

# ============================================
# DISTANCE
# ============================================
def compute_distance(img):
    binary = (img > 0)
    return distance_transform_cdt(~binary, metric='taxicab')

# ============================================
# UNION-FIND (H0)
# ============================================
class UnionFind:
    def __init__(self):
        self.parent = {}
        self.birth  = {}

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def make_set(self, x, t):
        self.parent[x] = x
        self.birth[x] = t

    def union(self, x, y, t, pairs):
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            if self.birth[rx] < self.birth[ry]:
                pairs.append((self.birth[ry], t))
                self.parent[ry] = rx
            else:
                pairs.append((self.birth[rx], t))
                self.parent[rx] = ry

def compute_H0(dist):

    coords = [(i,j) for i in range(dist.shape[0]) for j in range(dist.shape[1])]
    coords.sort(key=lambda p: dist[p])

    uf = UnionFind()
    active = set()
    pairs = []

    for p in coords:
        t = dist[p]
        uf.make_set(p, t)
        active.add(p)

        i,j = p
        neighbors = [(i+1,j),(i-1,j),(i,j+1),(i,j-1)]

        for n in neighbors:
            if n in active:
                uf.union(p, n, t, pairs)

    return pairs

# ============================================
# H1 (HOLES)
# ============================================
def get_holes(mask):

    comp = (~mask).astype(int)
    labels, num = label(comp)

    holes = []

    for lab in range(1, num+1):
        region = (labels == lab)

        if not (
            np.any(region[0,:]) or np.any(region[-1,:]) or
            np.any(region[:,0]) or np.any(region[:,-1])
        ):
            holes.append(region)

    return holes


def compute_H1_over_levels(dist):

    levels = list(range(int(np.max(dist)) + 1))

    prev_holes = []
    prev_ids = []
    birth_times = {}
    next_id = 0

    pairs = []

    for t in levels:

        mask = dist <= t
        holes = get_holes(mask)

        current_ids = []
        used_prev = set()

        for hole in holes:

            matched = None

            for idx, (pid, prev_hole) in enumerate(zip(prev_ids, prev_holes)):
                if np.logical_and(hole, prev_hole).sum() > 0:
                    matched = pid
                    used_prev.add(idx)
                    break

            if matched is not None:
                current_ids.append(matched)
            else:
                current_ids.append(next_id)
                birth_times[next_id] = t
                next_id += 1

        # detect deaths
        for idx, pid in enumerate(prev_ids):
            if idx not in used_prev:
                pairs.append((birth_times[pid], t))

        prev_holes = holes
        prev_ids   = current_ids

    return pairs

# ============================================
# FILTER
# ============================================
def filter_PD(pairs, min_p):
    return [(b,d) for (b,d) in pairs if (d - b) > min_p]

# ============================================
# PERSISTENCE IMAGE
# ============================================
def build_PI(pairs, n_bins=(32,32), sigma=1.5, B=10, P=10):

    diagram = [(b, d-b) for (b,d) in pairs]

    if len(diagram) == 0:
        return np.zeros(n_bins, dtype=np.float32)

    diagram = np.array(diagram)

    bx = np.linspace(0, B, n_bins[0])
    px = np.linspace(0, P, n_bins[1])

    Bx, Px = np.meshgrid(bx, px)

    img = np.zeros_like(Bx)

    for b,p in diagram:
        img += p * np.exp(-((Bx-b)**2 + (Px-p)**2) / (2*sigma**2))

    img = img / (np.max(img) + 1e-8)

    return img.astype(np.float32)



def compute(txt_path):
    """(2, 32, 32) persistence image exactly as in the PI_npy files."""
    data = np.loadtxt(txt_path)
    img = data[:, 2].reshape((80, 80))
    dist = compute_distance(img)
    h0 = filter_PD(compute_H0(dist), 0.3)
    h1 = filter_PD(compute_H1_over_levels(dist), 0.2)
    return np.stack([build_PI(h0), build_PI(h1)], axis=0)
