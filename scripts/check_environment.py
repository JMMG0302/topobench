"""Step 1 check: Python packages, GPU, and every data folder in paths.yaml.

Run from the repository folder:
    python scripts\\check_environment.py

Writes results/checks/environment.json (package versions and GPU, used to
pin requirements.txt) and results/checks/data_folders.csv (file counts).
Read-only: no data file is modified.
"""
import csv
import json
import os
import platform
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from topobench import config  # noqa: E402

PACKAGES = ["numpy", "scipy", "sklearn", "pandas", "matplotlib", "PIL",
            "yaml", "torch", "gudhi"]


def versions():
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in PACKAGES:
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "installed")
        except Exception:
            out[name] = "MISSING"
    try:
        import torch
        out["cuda_available"] = torch.cuda.is_available()
        out["cuda_version"] = torch.version.cuda
        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        out["cuda_available"] = False
    return out


def count(folder, ext):
    if not os.path.isdir(folder):
        return None
    with os.scandir(folder) as it:
        return sum(1 for e in it if e.is_file() and e.name.lower().endswith(ext))


def main():
    paths = config.load_paths()
    out_dir = os.path.join(config.REPO_ROOT, "results", "checks")
    os.makedirs(out_dir, exist_ok=True)

    env = versions()
    print("=== Environment ===")
    for k, v in env.items():
        print(f"  {k:15s} {v}")
    with open(os.path.join(out_dir, "environment.json"), "w") as f:
        json.dump(env, f, indent=2)

    print("\n=== Data folders (file counts) ===")
    rows, problems = [], 0
    for reg in paths["regimes"]:
        folders = {
            "geometry_txt": (config.subdir(paths, reg, "geometry_txt"), ".txt"),
            "image_png": (config.subdir(paths, reg, "image_png"), ".png"),
            "ecb_k2": (config.subdir(paths, reg, "ecb_k2"), ".txt"),
            "hd": (config.hd_dir(paths, reg), ".txt"),
        }
        counts = {k: count(p, ext) for k, (p, ext) in folders.items()}
        missing = [k for k, c in counts.items() if c is None]
        problems += len(missing)
        status = "OK" if not missing else "MISSING: " + ", ".join(missing)
        rows.append([reg["name"]] + [counts[k] for k in folders] + [status])
        print(f"  {reg['name']:9s} txt={counts['geometry_txt']} png={counts['image_png']} "
              f"ecb_k2={counts['ecb_k2']} hd={counts['hd']}  -> {status}")
    with open(os.path.join(out_dir, "data_folders.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["regime", "geometry_txt", "image_png", "ecb_k2", "hd", "status"])
        w.writerows(rows)

    pkg_missing = [k for k in PACKAGES if env.get(k) == "MISSING" and k != "gudhi"]
    print()
    if pkg_missing or problems or not env.get("cuda_available"):
        if pkg_missing:
            print("Missing packages:", ", ".join(pkg_missing))
        if problems:
            print("Some data folders were not found: check configs\\paths.yaml")
        if not env.get("cuda_available"):
            print("No CUDA GPU visible to PyTorch: training would run on CPU (very slow).")
    else:
        print("OK - environment and all data folders found.")
    print("Results saved in results\\checks\\")


if __name__ == "__main__":
    main()
