"""Identify the base geometry used to generate each "ave" session.

The ave sessions were made with the "optimal" generator (notebook
ANN_Data_averation, --num 2000 --seed 777), but each session used a different
base layout and the notebook only kept the last one (a later, unused run).

The generator rotates and shifts the base with random draws that do not depend
on the base itself, then applies a short annealing. The final sample differs
from its rotated/shifted base by only ~2-3 % of the pixels, against ~35-45 % for
any other base. So, for each ave session:

  1. apply the sample-001 rotation and shift to every candidate base
     (all txt geometries of the five families + topo_base_file),
  2. rank candidates by pixel difference with the session's 001_data.txt,
  3. confirm the best candidates by regenerating samples 001-003 with the full
     generator and comparing the files exactly.

Read-only. Takes roughly 10-20 minutes (50,000 candidate files).

    python scripts\\find_ave_base.py

Writes results/checks/ave_base_search.csv.
"""
import contextlib
import csv
import io
import os
import shutil
import sys
import tempfile
from glob import glob

import numpy as np
from scipy.ndimage import rotate as nd_rotate

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from topobench import config                                   # noqa: E402
from topobench.generation import optimal as O                  # noqa: E402
from topobench.generation.base_geometry import (               # noqa: E402
    load_grid_from_triplets, remesh_grid_to_N)
from topobench.generation.batch import run_batch               # noqa: E402

SEED = 777          # seed of notebook ANN_Data_averation
N_CONFIRM = 3       # samples regenerated to confirm a candidate
TOP_K = 3           # candidates confirmed per session


def mask_of(path):
    return (np.loadtxt(path)[:, 2].reshape(80, 80) > 0.5).astype(np.uint8)


def read_norm(path):
    with open(path, "rb") as f:
        return f.read().replace(b"\r\n", b"\n")


def main():
    paths = config.load_paths()
    regs = {r["name"]: r for r in paths["regimes"]}

    # rotation / shift of sample 001: same draws as StructuredGeometryGenerator.run()
    seed0 = int(np.random.SeedSequence(SEED).spawn(1)[0].generate_state(1, dtype=np.uint32)[0])
    cfg = O.GeneratorConfig(random_seed=seed0)
    rng = np.random.default_rng(seed0)
    deg = rng.uniform(cfg.deg_range[0], cfg.deg_range[1])
    dy = rng.integers(cfg.shift_px_range[0], cfg.shift_px_range[1] + 1)
    dx = rng.integers(cfg.shift_px_range[0], cfg.shift_px_range[1] + 1)
    xs = np.linspace(0, 1, 80)
    X, Y = np.meshgrid(xs, xs, indexing="xy")
    anchor = ((X >= 0.0) & (X <= cfg.anchor_x_max) &
              (Y >= cfg.anchor_y_range[0]) & (Y <= cfg.anchor_y_range[1]))

    def transformed(path):
        g, gx, gy = load_grid_from_triplets(path)
        g, _, _ = remesh_grid_to_N(g, gx, gy, N=80)
        g = nd_rotate(g, angle=deg, reshape=False, order=0, mode="constant", cval=0).astype(np.uint8)
        g = np.roll(g, shift=dy, axis=0)
        g = np.roll(g, shift=dx, axis=1).astype(np.uint8)
        g[anchor] = 1
        return g

    # candidates
    cands = []
    if paths.get("topo_base_file") and os.path.isfile(paths["topo_base_file"]):
        cands.append(paths["topo_base_file"])
    for fam in ("explosive", "islands", "solids", "max", "optimal"):
        cands += sorted(glob(os.path.join(config.subdir(paths, regs[fam], "geometry_txt"), "*_data.txt")))
    print(f"{len(cands)} candidate base files")

    targets = {n: config.subdir(paths, regs[n], "geometry_txt") for n in ("ave_1", "ave_2", "ave_3")}
    t001 = {n: mask_of(os.path.join(d, "001_data.txt")) for n, d in targets.items()}

    dist = {n: np.empty(len(cands)) for n in targets}
    for i, p in enumerate(cands):
        try:
            g = transformed(p)
        except Exception:
            for n in targets: dist[n][i] = np.inf
            continue
        for n in targets:
            dist[n][i] = np.mean(g != t001[n])
        if (i + 1) % 5000 == 0:
            print(f"  {i + 1}/{len(cands)} screened")

    rows = []
    tmp = tempfile.mkdtemp(prefix="ave_base_")
    cwd = os.getcwd()
    try:
        os.chdir(tmp)   # make sure no stray TopoData_processed.txt is picked up
        for n, d in targets.items():
            order = np.argsort(dist[n])[:TOP_K]
            print(f"\n{n}: best candidates {[(os.path.basename(cands[k]), round(float(dist[n][k]), 3)) for k in order]}")
            for k in order:
                os.environ["TOPO_BASE_FILE"] = cands[k]
                with contextlib.redirect_stdout(io.StringIO()):
                    s = run_batch("optimal", num_structures=N_CONFIRM, random_seed=SEED,
                                  output_root=os.path.join(tmp, n), png_dpi=200, save_pi_vectors=False)
                same = [read_norm(os.path.join(s, "txt", f"{j:03d}_data.txt")) ==
                        read_norm(os.path.join(d, f"{j:03d}_data.txt")) for j in range(1, N_CONFIRM + 1)]
                status = "IDENTICAL" if all(same) else f"{sum(same)}/{N_CONFIRM} identical"
                print(f"   {cands[k]}  ->  {status}")
                rows.append([n, cands[k], round(float(dist[n][k]), 4), status])
    finally:
        os.chdir(cwd)
        shutil.rmtree(tmp, ignore_errors=True)

    out = os.path.join(config.REPO_ROOT, "results", "checks")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "ave_base_search.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["session", "candidate_base", "pixel_difference_001", "regeneration"]); w.writerows([[r[0], config.rel(r[1], paths), *r[2:]] for r in rows])
    print("\nSaved results/checks/ave_base_search.csv")


if __name__ == "__main__":
    main()
