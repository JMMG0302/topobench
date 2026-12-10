"""Check that the generation code reproduces the released geometries.

For each family, regenerates the first ``--n`` structures with the original
seed into a temporary folder and compares every ``txt/NNN_data.txt`` with the
dataset file of the same number (line endings normalised). Read-only for the
dataset; the temporary folder is deleted at the end.

    python scripts\\verify_generation.py                 (all families, n = 3)
    python scripts\\verify_generation.py --family max --n 5

Writes results/checks/generation_check.csv.
"""
import argparse
import contextlib
import csv
import io
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from topobench import config                       # noqa: E402
from topobench.generation.batch import run_batch   # noqa: E402


def read_norm(path):
    with open(path, "rb") as f:
        return f.read().replace(b"\r\n", b"\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default=None, help="one entry of generation.yaml (default: all)")
    ap.add_argument("--n", type=int, default=3, help="structures to regenerate per family")
    args = ap.parse_args()

    paths = config.load_paths()
    gen = config.load_yaml("generation.yaml")
    regimes = {r["name"]: r for r in paths["regimes"]}
    d = gen["defaults"]

    rows = []
    tmp = tempfile.mkdtemp(prefix="topobench_gen_")
    cwd = os.getcwd()
    os.chdir(tmp)   # avoid picking up a stray TopoData_processed.txt
    try:
        for fam in ([args.family] if args.family else list(gen["families"])):
            generator, entry, base = config.generation_spec(paths, gen, fam)
            os.environ.pop("TOPO_BASE_FILE", None)
            if base:
                os.environ["TOPO_BASE_FILE"] = base
            data_txt = config.subdir(paths, regimes[fam], "geometry_txt")
            with contextlib.redirect_stdout(io.StringIO()):
                session = run_batch(
                    family=generator, num_structures=args.n,
                    N=d["N"], phi_target=d["phi"], phi_tol=d["phi_tol"], K_max=d["K_max"],
                    shape_prob_alpha=tuple(d["alpha"]), random_seed=entry["seed"],
                    output_root=os.path.join(tmp, fam), png_dpi=d["dpi"],
                    post_radius=d["post_radius"], post_pthr=d["post_pthr"], post_iters=d["post_iter"],
                    unique=d["unique"], retries=d["retries"], min_hamming=d["min_hamming"],
                    ref_cap=d["ref_cap"], ref_sample=d["ref_sample"], save_pi_vectors=False)
            for k in range(1, args.n + 1):
                sid = f"{k:03d}"
                ref = os.path.join(data_txt, f"{sid}_data.txt")
                new = os.path.join(session, "txt", f"{sid}_data.txt")
                if not os.path.exists(ref):
                    status = "not in dataset (not simulated)"
                else:
                    status = "IDENTICAL" if read_norm(ref) == read_norm(new) else "DIFFERENT"
                rows.append([fam, sid, status])
                print(f"{fam:9s} {sid}: {status}")
    finally:
        os.chdir(cwd)
        shutil.rmtree(tmp, ignore_errors=True)

    out = os.path.join(config.REPO_ROOT, "results", "checks")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "generation_check.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["family", "sample", "status"]); w.writerows(rows)
    print("\nSaved results/checks/generation_check.csv")


if __name__ == "__main__":
    main()
