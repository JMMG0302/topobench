"""Stage 3b: train the networks (re-run of Table 2).

For each implementation, descriptor, model and seed, trains one network and
stores weights, learning curve, validation predictions and metrics in
``results/runs/<impl>/<DESCRIPTOR>/<model>/seed_<s>/`` (CNN-only, which does not
use a descriptor, in ``results/runs/<impl>/CNN/cnn/seed_<s>/``).
Finished runs are skipped, so the command can be stopped and restarted.

Examples
--------
    python scripts\\04_train.py --smoke                       1-epoch test of every model (results/smoke)
    python scripts\\04_train.py --impl A --seeds 42           one implementation, one seed
    python scripts\\04_train.py --impl C --monitor            with the live progress window
    python scripts\\04_train.py                               everything: A, B, C x seeds 42-46
"""
import argparse
import functools
import json
import os
import sys
import time

print = functools.partial(print, flush=True)   # show progress immediately, also in log files

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from topobench import config                                        # noqa: E402
from topobench.networks import MODELS                               # noqa: E402
from topobench.networks.data import load_dataset, load_split, descriptor_rows   # noqa: E402


def parse_seeds(s, default):
    if s is None:
        return default
    if "-" in s:
        a, b = s.split("-"); return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--impl", nargs="+", default=["A", "B", "C"])
    ap.add_argument("--seeds", default=None, help="e.g. 42-46 or 42,43")
    ap.add_argument("--descriptors", nargs="+", default=None)
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="1 epoch, seed 42, output in results/smoke (timing test)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--monitor", action="store_true",
                    help="also open the live progress window (scripts/monitor_training.py)")
    args = ap.parse_args()

    import torch
    from sklearn.preprocessing import StandardScaler
    from topobench.networks.train import train_one

    paths = config.load_paths()
    tcfg = config.load_training()
    seeds = [42] if args.smoke else parse_seeds(args.seeds, tcfg["seeds"])
    max_epochs = 1 if args.smoke else args.max_epochs
    out_root = args.out or os.path.join(config.REPO_ROOT, "results", "smoke" if args.smoke else "runs")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU (slow)")

    data = load_dataset(paths)
    tr, va = load_split(paths)
    y_np = data["hd"]
    y = torch.as_tensor(y_np, dtype=torch.float32, device=dev).reshape(-1, 1)

    t_all = time.time()
    for impl in args.impl:
        icfg = tcfg["implementations"][impl]
        img = torch.as_tensor(data[f"img_{icfg['image_resize']}"], device=dev).float().div_(255.0).unsqueeze(1)
        descs = args.descriptors or icfg["descriptors"]
        jobs = []
        if "cnn" in args.models:
            jobs.append(("CNN", "cnn"))
        for d in descs:
            if d not in icfg["descriptors"]:
                continue
            jobs += [(d, m) for m in args.models if m != "cnn"]

        # session file and live progress file, read by scripts/monitor_training.py
        os.makedirs(os.path.join(out_root, impl), exist_ok=True)
        progress_file = os.path.join(out_root, impl, "_progress.json")
        with open(os.path.join(out_root, impl, "_session.json"), "w") as f:
            json.dump({"implementation": impl, "started": time.time(),
                       "started_text": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "max_epochs": max_epochs or tcfg["schedule"]["max_epochs"],
                       "jobs": [[d, m, s] for d, m in jobs for s in seeds]}, f, indent=1)

        if args.monitor and not args.smoke:
            # separate process: closing the window never stops the training
            import subprocess
            subprocess.Popen([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                           "monitor_training.py"),
                              "--impl", impl, "--runs", out_root],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        cache = {}
        for d, m in jobs:
            if d not in cache:
                if d == "CNN":
                    X, prov = None, {}
                else:
                    X = descriptor_rows(d, data, paths).astype(np.float32)
                    prov = {"descriptor_archive": f"data_derived/descriptors/{'PI_IMG' if d == 'PI_VEC' else d}.npz"}
                    if icfg.get("scale_descriptor", True):
                        sc = StandardScaler().fit(X[tr])
                        X = sc.transform(X).astype(np.float32)
                        prov["scaler"] = "StandardScaler fit on training rows"
                cache = {d: (X, prov)}                     # keep one descriptor in memory
            X, prov = cache[d]
            tda = torch.as_tensor(X, device=dev) if X is not None else None
            batch = {"img": img, "tda": tda, "y": y, "y_np": y_np, "train_idx": tr, "val_idx": va,
                     "regime": data["regime"], "id": data["id"],
                     "tda_dim": (X.shape[1] if X is not None and X.ndim == 2 else None),
                     "provenance": {**prov, "split": "results/split/split_seed42.npz",
                                    "dataset": "data_derived/dataset.npz",
                                    "image_resize": icfg["image_resize"]}}
            for seed in seeds:
                od = os.path.join(out_root, impl, d, m, f"seed_{seed}")
                if os.path.exists(os.path.join(od, "metrics.json")) and not args.smoke:
                    print(f"[{impl} {d:6s} {m:7s} seed {seed}] done already - skipped")
                    continue
                r = train_one(impl, d, m, seed, tcfg, batch, od, max_epochs=max_epochs, device=dev,
                              progress_file=progress_file)
                print(f"[{impl} {d:6s} {m:7s} seed {seed}] RMSE val {r['rmse_val']:8.2f}  R2 val {r['r2_val']:.4f}  "
                      f"best epoch {r['best_epoch']:3d}/{r['epochs_run']:3d}  "
                      f"{r['time']['train_seconds'] / 60:.1f} min ({r['time']['mean_epoch_seconds']:.1f} s/epoch)  "
                      f"params {r['parameters']:,}")
    print(f"\nTotal time {(time.time() - t_all) / 3600:.2f} h")


if __name__ == "__main__":
    main()
