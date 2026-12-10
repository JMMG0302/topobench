"""Stage 2: compute the topological descriptors of all 56,000 geometries.

Corrected implementations (Section 5.3). Each descriptor is stored as ONE
compressed NumPy archive instead of 56,000 small text files:

    data_derived/descriptors/<DESCRIPTOR>.npz
        X       float32 array, one row per geometry (PI_IMG: N x 2 x 32 x 32)
        regime  regime name of each row   (e.g. "islands")
        id      sample number of each row (e.g. "001"), matching txt/png/HD files

Rows follow configs/paths.yaml (regime order) and the sorted file names.
float32 is lossless here: SV, PL (x2 scaling), ECC and ECB values are integers,
and the persistence images were float32 in the original code too.
PI_VEC is not stored separately: it is PI_IMG reshaped to N x 2048.
The existing descriptor folders of the dataset are never modified.

Each run also writes results/descriptors/<DESCRIPTOR>_log.json with the time
taken (total and per geometry), number of workers, CPU, library versions,
errors, the SHA-256 of the archive and, for PL, the landscape-window check.

Examples
--------
    python scripts\\02_compute_descriptors.py --descriptor all --limit 20   (quick test)
    python scripts\\02_compute_descriptors.py --descriptor all
    python scripts\\02_compute_descriptors.py --descriptor PL
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from glob import glob
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from topobench import config                          # noqa: E402
from topobench.descriptors import get                  # noqa: E402

COMPUTED = ("SV", "PL", "ECC", "ECB", "PI_IMG")        # PI_VEC = PI_IMG reshaped


def _work(job):
    """Compute one descriptor for one geometry. Returns (index, vector, extra, error)."""
    i, name, txt_path = job
    try:
        mod = get(name)
        if name == "PL":
            vec, extra = mod.compute(txt_path, return_overflow=True)
        else:
            vec, extra = mod.compute(txt_path), None
        return i, np.asarray(vec, dtype=np.float64), extra, None
    except Exception as e:
        return i, None, None, f"{os.path.basename(txt_path)}: {type(e).__name__}: {e}"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(name, paths, limit, workers):
    out_dir = os.path.join(config.output_dir(paths, "descriptors"), "descriptors")
    log_dir = os.path.join(config.REPO_ROOT, "results", "descriptors")
    os.makedirs(out_dir, exist_ok=True); os.makedirs(log_dir, exist_ok=True)

    files, regimes, ids = [], [], []
    for reg in paths["regimes"]:
        fs = sorted(glob(os.path.join(config.subdir(paths, reg, "geometry_txt"), "*_data.txt")))
        if limit:
            fs = fs[:limit]
        files += fs
        regimes += [reg["name"]] * len(fs)
        ids += [os.path.basename(f).split("_")[0] for f in fs]

    print(f"[{name}] {len(files)} geometries, {workers} worker processes")
    t0 = time.time()
    X, extras, errors = [None] * len(files), [], []
    with Pool(processes=workers) as pool:
        jobs = [(i, name, f) for i, f in enumerate(files)]
        for k, (i, vec, extra, err) in enumerate(pool.imap_unordered(_work, jobs, chunksize=50), 1):
            if err:
                errors.append(err)
            else:
                X[i] = vec
                if extra is not None:
                    extras.append(extra)
            if k % 5000 == 0:
                print(f"  {k}/{len(files)}  ({time.time() - t0:.0f} s)")
    elapsed = time.time() - t0
    if errors:
        print(f"[{name}] {len(errors)} errors, e.g. {errors[:3]} - archive not written")
    else:
        X = np.stack(X)
        X32 = X.astype(np.float32)
        lossless = bool(np.array_equal(X32.astype(np.float64), X)) if name != "PI_IMG" else True
        out = os.path.join(out_dir, f"{name}.npz")
        np.savez_compressed(out, X=X32, regime=np.array(regimes), id=np.array(ids))

    import gudhi, scipy
    log = {
        "descriptor": name,
        "archive": None if errors else config.rel(os.path.join(out_dir, f"{name}.npz"), paths),
        "sha256": None if errors else sha256(os.path.join(out_dir, f"{name}.npz")),
        "shape": None if errors else list(X32.shape),
        "float32_lossless": None if errors else lossless,
        "n_geometries": len(files),
        "per_regime": {r["name"]: regimes.count(r["name"]) for r in paths["regimes"]},
        "n_errors": len(errors), "errors": errors[:50],
        "time": {
            "elapsed_seconds": round(elapsed, 1),
            "workers": workers,
            "cpu_seconds_per_geometry": round(elapsed * workers / max(1, len(files)), 4),
            "estimated_single_core_hours_56000": round(elapsed * workers / max(1, len(files)) * 56000 / 3600, 2),
        },
        "machine": {"platform": platform.platform(), "processor": platform.processor(),
                    "cpu_count": os.cpu_count()},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "gudhi": gudhi.__version__},
    }
    if name == "PL" and extras:
        ov = np.array(extras); T = get("PL").T
        log["landscape_window"] = {"T": T, "max_scaled_death": float(ov.max()),
                                   "geometries_with_bars_beyond_T": int(np.sum(ov > T))}
    with open(os.path.join(log_dir, f"{name}_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    msg = f"[{name}] {elapsed / 60:.1f} min"
    if not errors:
        msg += f" -> {name}.npz {tuple(X32.shape)}"
    if name == "PL" and extras:
        msg += f"; bars beyond T: {log['landscape_window']['geometries_with_bars_beyond_T']}"
    print(msg)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--descriptor", required=True, help=f"one of {', '.join(COMPUTED)}, or 'all'")
    ap.add_argument("--limit", type=int, default=None,
                    help="only the first N geometries of each folder (testing)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    names = COMPUTED if args.descriptor == "all" else [args.descriptor]
    for n in names:
        if n not in COMPUTED:
            ap.error(f"unknown descriptor {n!r} (PI_VEC is PI_IMG reshaped)")
    paths = config.load_paths()
    for n in names:
        run(n, paths, args.limit, args.workers)


if __name__ == "__main__":
    main()
