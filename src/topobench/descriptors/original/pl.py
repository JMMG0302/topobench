"""ORIGINAL persistence landscapes (notebook PL_vectorization).

Reproduces the ``PL/*.txt`` files currently on disk: diagrams scaled by 2 and
sampled at T_scaled = 2 * T = 80 steps, i.e. 2 x 5 x 80 = 800 values. The PL
networks of the first submission were trained on 400-value vectors (an earlier
run of this notebook whose files were overwritten); ``compute400`` returns the
first 40 steps of each layer.

Differences with Section 5.3 (corrected in ``topobench.descriptors.pl``): H0
checks only the lower and right neighbours; holes are 4-connected.
"""
import os
import numpy as np
from scipy.ndimage import distance_transform_cdt, label

# =========================================================
# CONFIGURATION
# =========================================================



K = 5   # number of landscape layers
T = 40  # ✅ truncated filtration


# =========================================================
# TXT → IMAGE
# =========================================================

def load_txt_as_image(path):
    data = np.loadtxt(path)

    x, y, v = data[:,0], data[:,1], data[:,2]

    xs = np.unique(x)
    ys = np.unique(y)

    nx, ny = len(xs), len(ys)

    x_map = {val:i for i,val in enumerate(xs)}
    y_map = {val:i for i,val in enumerate(ys)}

    img = np.zeros((ny, nx))

    for xv, yv, val in zip(x, y, v):
        img[y_map[yv], x_map[xv]] = val

    return img


def binarize(img):
    return (img > 0.5).astype(np.uint8)


# =========================================================
# DISTANCE
# =========================================================

def compute_distance(img):
    return distance_transform_cdt(~(img > 0), metric='taxicab')


# =========================================================
# H0 (Union-Find)
# =========================================================

class UF:
    def __init__(self):
        self.parent = {}
        self.birth = {}

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def make(self, x, t):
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

    uf = UF()
    active = set()
    pairs = []

    for p in coords:
        t = dist[p]
        uf.make(p, t)
        active.add(p)

        i, j = p
        for n in [(i+1,j), (i,j+1)]:
            if n in active:
                uf.union(p, n, t, pairs)

    return pairs


# =========================================================
# H1
# =========================================================

def get_holes(mask):
    lab, num = label(~mask)

    holes = []
    for i in range(1, num+1):
        region = (lab == i)

        if (np.any(region[0,:]) or np.any(region[-1,:]) or
            np.any(region[:,0]) or np.any(region[:,-1])):
            continue

        holes.append(region)

    return holes


def compute_H1(dist):
    prev, prev_id = [], []
    birth = {}
    next_id = 0
    pairs = []

    for t in range(int(dist.max())+1):
        mask = (dist <= t)
        holes = get_holes(mask)

        curr = []
        used = set()

        for h in holes:
            match = None

            for i, (pid, ph) in enumerate(zip(prev_id, prev)):
                if (h & ph).sum() > 0:
                    match = pid
                    used.add(i)
                    break

            if match is not None:
                curr.append(match)
            else:
                curr.append(next_id)
                birth[next_id] = t
                next_id += 1

        for i, pid in enumerate(prev_id):
            if i not in used:
                pairs.append((birth[pid], t))

        prev, prev_id = holes, curr

    return pairs


# =========================================================
# LANDSCAPE (T=40)
# =========================================================

def build_landscape(pairs, K=5, T=40):

    L = np.zeros((K, T))

    for t in range(T):

        values = []

        for (b, d) in pairs:

            if np.isfinite(d) and b < d:
                if b <= t <= d:
                    values.append(min(t - b, d - t))

        values.sort(reverse=True)

        for k in range(min(K, len(values))):
            L[k, t] = values[k]

    return L




def compute(txt_path):
    """800-value vector exactly as in the PL files on disk."""
    img = binarize(load_txt_as_image(txt_path))
    dist = compute_distance(img)
    H0 = compute_H0(dist)
    H1 = compute_H1(dist)
    H0_scaled = [(2*b, 2*d) for (b, d) in H0]
    H1_scaled = [(2*b, 2*d) for (b, d) in H1]
    T_scaled = 2 * T
    L0 = build_landscape(H0_scaled, K, T_scaled)
    L1 = build_landscape(H1_scaled, K, T_scaled)
    return np.concatenate([L0.flatten(), L1.flatten()])


def compute400(txt_path):
    """First 40 steps of each landscape layer (2 x 5 x 40 = 400 values)."""
    return compute(txt_path).reshape(2, K, 2 * T)[:, :, :T].reshape(-1)

FMT = "%.6f"
