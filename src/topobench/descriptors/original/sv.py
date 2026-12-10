"""ORIGINAL simple vectorization (notebook Simple_Vectorization_vect).

Kept unchanged so that the descriptor files of the first submission
(``simple/*.txt``) can be reproduced. Differences with Section 5.3, corrected in
``topobench.descriptors.sv``:

* H0: when a pixel enters the filtration, only its lower and right neighbours
  are checked, so neighbours that entered earlier above or to the left are
  never joined (a 2 x 2 conductive block stays as separate components).
* H1: holes are labelled with scipy.ndimage.label's default 4-connectivity
  (Section 5.3: non-conductive phase 8-connected).
"""
import os
import numpy as np
from scipy.ndimage import distance_transform_cdt, label

# ============================================
# CONFIGURATION
# ============================================



K0 = 20
K1 = 20


# ============================================
# TXT → GRID (REQUIRED FOR TDA)
# ============================================

def load_txt_as_image(path, round_decimals=6):
    data = np.loadtxt(path)

    x = np.round(data[:, 0], round_decimals)
    y = np.round(data[:, 1], round_decimals)
    v = data[:, 2]

    xs = np.unique(x)
    ys = np.unique(y)

    nx = len(xs)
    ny = len(ys)

    x_to_idx = {val: i for i, val in enumerate(xs)}
    y_to_idx = {val: i for i, val in enumerate(ys)}

    img = np.zeros((ny, nx))

    for xv, yv, val in zip(x, y, v):
        img[y_to_idx[yv], x_to_idx[xv]] = val

    return img


def binarize(img, threshold=0.5):
    return (img > threshold).astype(np.uint8)


# ============================================
# DISTANCE TRANSFORM
# ============================================

def compute_distance(img):
    return distance_transform_cdt(~(img > 0), metric='taxicab')


# ============================================
# H0 (UNION-FIND)
# ============================================

class UnionFind:
    def __init__(self):
        self.parent = {}
        self.birth = {}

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
    coords = [(i, j) for i in range(dist.shape[0]) for j in range(dist.shape[1])]
    coords.sort(key=lambda p: dist[p])

    uf = UnionFind()
    active = set()
    pairs = []

    for p in coords:
        t = dist[p]
        uf.make_set(p, t)
        active.add(p)

        i, j = p
        neighbors = [(i+1,j), (i,j+1)]  # NOTE: only down/right neighbours (see module docstring)

        for n in neighbors:
            if n in active:
                uf.union(p, n, t, pairs)

    return pairs


# ============================================
# H1 (HOLES)
# ============================================

def get_holes(mask):
    labels, num = label(~mask)

    holes = []

    for i in range(1, num + 1):
        region = (labels == i)

        if not (
            np.any(region[0,:]) or np.any(region[-1,:]) or
            np.any(region[:,0]) or np.any(region[:,-1])
        ):
            holes.append(region)

    return holes


def compute_H1_over_levels(dist):

    levels = range(int(dist.max()) + 1)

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
                if (hole & prev_hole).sum() > 0:
                    matched = pid
                    used_prev.add(idx)
                    break

            if matched is not None:
                current_ids.append(matched)
            else:
                current_ids.append(next_id)
                birth_times[next_id] = t
                next_id += 1

        # deaths
        for idx, pid in enumerate(prev_ids):
            if idx not in used_prev:
                pairs.append((birth_times[pid], t))

        prev_holes = holes
        prev_ids = current_ids

    return pairs


# ============================================
# VECTOR BUILDING
# ============================================

def persistence_from_pairs(pairs, remove_inf=False):
    vals = []

    for b, d in pairs:
        if remove_inf and (d == np.inf or np.isinf(d)):
            continue
        vals.append(d - b)

    return np.array(vals)


def vectorize_persistence(persistences, k):
    if len(persistences) == 0:
        return np.zeros(k)

    sorted_p = np.sort(persistences)[::-1]

    if len(sorted_p) >= k:
        return sorted_p[:k]
    else:
        out = np.zeros(k)
        out[:len(sorted_p)] = sorted_p
        return out


def build_vector(img):

    dist = compute_distance(img)

    h0 = compute_H0(dist)
    h1 = compute_H1_over_levels(dist)

    p0 = persistence_from_pairs(h0, remove_inf=True)
    p1 = persistence_from_pairs(h1, remove_inf=False)

    p1 = p1[p1 > 0]

    Pi0 = vectorize_persistence(p0, K0)
    Pi1 = vectorize_persistence(p1, K1)

    return np.concatenate([Pi0, Pi1])




def compute(txt_path):
    """40-value vector exactly as written by the original notebook (saved with %.2f)."""
    return build_vector(binarize(load_txt_as_image(txt_path)))

FMT = "%.2f"
