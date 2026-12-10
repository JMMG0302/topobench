"""Stage 3a: assemble the network dataset once (images, targets, split).

Reads the 56,000 PNG images and dissipation files and writes:

    data_derived/dataset.npz          images (nearest and bicubic 80x80, uint8),
                                      dissipation, regime, id
    results/split/split_seed42.npz    train / validation indices (80/20, seed 42)
    results/split/validation_samples.csv
    results/checks/dataset_log.json   counts per folder, time, SHA-256

Run once, before training:
    python scripts\\03_build_dataset.py
"""
import csv
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from topobench import config                                   # noqa: E402
from topobench.networks.data import build_dataset, dataset_path, make_split   # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    paths = config.load_paths()
    tcfg = config.load_training()
    t0 = time.time()
    print("Reading images and dissipation values ...")
    data, counts = build_dataset(paths)
    out = dataset_path(paths)
    np.savez_compressed(out, **data)

    n = len(data["hd"])
    tr, va = make_split(n, tcfg["split"]["test_size"], tcfg["split"]["seed"])
    sdir = os.path.join(config.REPO_ROOT, "results", "split")
    os.makedirs(sdir, exist_ok=True)
    np.savez(os.path.join(sdir, "split_seed42.npz"), train_idx=tr, val_idx=va,
             regime=data["regime"], id=data["id"])
    with open(os.path.join(sdir, "validation_samples.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["row", "regime", "id"])
        for k in sorted(va):
            w.writerow([k, data["regime"][k], data["id"][k]])

    log = {"n_samples": n, "n_train": len(tr), "n_val": len(va), "per_folder": counts,
           "hd_range": [float(data["hd"].min()), float(data["hd"].max())],
           "pixels_differing_nearest_vs_bicubic_mean": float(
               (data["img_nearest"] != data["img_bicubic"]).sum(axis=(1, 2)).mean()),
           "seconds": round(time.time() - t0, 1),
           "dataset_file": config.rel(out, paths), "sha256": sha256(out)}
    cdir = os.path.join(config.REPO_ROOT, "results", "checks")
    os.makedirs(cdir, exist_ok=True)
    with open(os.path.join(cdir, "dataset_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    print(f"\n{n} samples ({len(tr)} train / {len(va)} validation) -> {out}")
    print(f"dissipation range {log['hd_range']}, {log['seconds']} s")
    if n != 56000:
        print("WARNING: expected 56,000 samples - check results/checks/dataset_log.json")


if __name__ == "__main__":
    main()
