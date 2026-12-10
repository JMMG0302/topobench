"""Checks for the descriptor stage (read-only for the dataset).

1. ORIGINAL code vs the descriptor files of the first submission
   (simple/, PL/, ECC/, euler_mod/k_2/, PI_npy/): must be identical.
2. CORRECTED code, Euler-Poincare consistency: chi(t) from cell counts
   (Eq. 25) equals beta0(t) - beta1(t) from the persistence diagrams.
3. How much the corrections change each descriptor (relative L2 change).
4. If the descriptor archives exist (data_derived/descriptors/*.npz), the
   checked rows are re-computed and compared, and NaNs are checked.

Uses --n random geometries per data folder (fixed seed).

    python scripts\\verify_descriptors.py --n 20

Writes results/checks/descriptor_check.csv and descriptor_summary.txt.
"""
import argparse
import csv
import os
import sys
from glob import glob

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from topobench import config                                        # noqa: E402
from topobench.descriptors import DESCRIPTORS, get                    # noqa: E402
from topobench.descriptors import original as ORIG                   # noqa: E402
from topobench.descriptors import store                               # noqa: E402
from topobench.descriptors.common import (                           # noqa: E402
    load_geometry, manhattan_distance, persistence_diagrams, euler_characteristic)


def text_equal(vec, fmt, path):
    with open(path) as f:
        return f.read().split() == [fmt % v for v in np.ravel(vec)]


def original_matches(name, txt_path, sess_dir, sid):
    mod_name, sub, pattern = ORIG.FILES[name]
    ref = os.path.join(sess_dir, *sub.split("\\"), pattern.format(id=sid))
    if not os.path.exists(ref):
        return None
    m = ORIG.get(name)
    v = m.compute(txt_path)
    if name == "PI_IMG":
        return bool(np.array_equal(v, np.load(ref)))
    if name == "ECC":
        return bool(np.array_equal(v, np.loadtxt(ref)))
    return text_equal(v, m.FMT, ref)


def euler_poincare_ok(txt_path):
    dist = manhattan_distance(load_geometry(txt_path))
    h0, h1 = persistence_diagrams(dist)
    for t in range(int(dist.max()) + 1):
        b0 = 1 + np.sum((h0[:, 0] <= t) & (h0[:, 1] > t))     # + essential class
        b1 = np.sum((h1[:, 0] <= t) & (h1[:, 1] > t))
        if euler_characteristic(dist <= t) != b0 - b1:
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="geometries per data folder")
    args = ap.parse_args()
    paths = config.load_paths()
    rng = np.random.default_rng(0)
    derived = os.path.join(config.output_dir(paths, "descriptors"), "descriptors")
    archives = {}
    for d in DESCRIPTORS:
        src = "PI_IMG" if d == "PI_VEC" else d
        if os.path.exists(os.path.join(derived, f"{src}.npz")):
            X, reg_, id_ = store.load(d, paths)
            archives[d] = (X, {(r, i): k for k, (r, i) in enumerate(zip(reg_, id_))})

    rows = []
    stats = {k: [] for k in ["orig_" + d for d in ORIG.FILES] + ["euler", "change_" + "SV", "change_PL",
             "change_ECC", "change_ECB", "change_PI_IMG"] + ["recomputed_" + d for d in DESCRIPTORS]}
    for reg in paths["regimes"]:
        sess = config.session_dir(paths, reg)
        files = sorted(glob(os.path.join(config.subdir(paths, reg, "geometry_txt"), "*_data.txt")))
        pick = rng.choice(len(files), size=min(args.n, len(files)), replace=False)
        for i in pick:
            p = files[i]
            sid = os.path.basename(p).split("_")[0]
            row = {"regime": reg["name"], "id": sid}
            for d in ORIG.FILES:                                   # 1
                r = original_matches(d, p, sess, sid)
                row["orig_" + d] = r
                if r is not None:
                    stats["orig_" + d].append(r)
            ok = euler_poincare_ok(p)                              # 2
            row["euler_poincare"] = ok; stats["euler"].append(ok)
            for d, fo in [("SV", lambda q: ORIG.get("SV").compute(q)),   # 3
                          ("PL", lambda q: ORIG.get("PL").compute400(q)),
                          ("ECC", lambda q: ORIG.get("ECC").compute(q)),
                          ("ECB", lambda q: ORIG.get("ECB").compute(q)),
                          ("PI_IMG", lambda q: ORIG.get("PI_IMG").compute(q))]:
                a = np.ravel(fo(p)).astype(float); b = np.ravel(get(d).compute(p)).astype(float)
                c = float(np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-12))
                row["change_" + d] = round(c, 4); stats["change_" + d].append(c)
            for d, (X, index) in archives.items():                 # 4
                k = index.get((reg["name"], sid))
                if k is None:
                    continue
                v = X[k]; ref = get(d).compute(p)
                good = (np.size(v) == np.size(ref)) and not np.isnan(v).any() and \
                    np.allclose(np.ravel(v), np.ravel(ref), atol=1e-5)
                row["recomputed_" + d] = good; stats["recomputed_" + d].append(good)
            rows.append(row)
        print(f"{reg['name']}: {len(pick)} geometries checked")

    out = os.path.join(config.REPO_ROOT, "results", "checks")
    os.makedirs(out, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("regime", "id"), k))
    with open(os.path.join(out, "descriptor_check.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

    lines = []
    for d in ORIG.FILES:
        s = stats["orig_" + d]
        lines.append(f"Original {d:7s} code reproduces dataset files: {sum(s)}/{len(s)}")
    s = stats["euler"]
    lines.append(f"Corrected: Euler-Poincare consistency (Eq. 25 vs diagrams): {sum(s)}/{len(s)}")
    for d in ("SV", "PL", "ECC", "ECB", "PI_IMG"):
        s = np.array(stats["change_" + d])
        lines.append(f"Change original -> corrected {d:7s}: median {np.median(s):.2f}, max {np.max(s):.2f} (relative L2)")
    for d in DESCRIPTORS:
        s = stats["recomputed_" + d]
        if s:
            lines.append(f"Recomputed {d:7s} files correct: {sum(s)}/{len(s)}")
    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join(out, "descriptor_summary.txt"), "w") as f:
        f.write(text + "\n")
    print("\nSaved results/checks/descriptor_check.csv and descriptor_summary.txt")


if __name__ == "__main__":
    main()
