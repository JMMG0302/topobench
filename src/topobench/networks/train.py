"""Training of one model (one implementation, descriptor, model and seed).

Protocol (configs/training.yaml): Adam, MSE loss, batch 64, up to 200 epochs,
early stopping when the validation MSE has not improved by more than
``min_delta`` for ``patience`` (= 50) epochs; the weights of the best
validation epoch are kept. Implementation-specific settings (weight decay,
gradient clipping, alpha learning rate, image resampling, descriptor scaling)
come from the ``implementations`` section.

All tensors are kept on the GPU and batches are drawn with a seeded generator,
so a run is repeatable for a given seed on the same machine and software.

Written for every run, in ``<out>/<impl>/<DESCRIPTOR or CNN>/<model>/seed_<s>/``:
    weights.pt         best-epoch state_dict (CPU tensors)
    history.csv        epoch, train_mse, val_mse, seconds[, alpha]
    predictions.csv    validation samples: regime, id, y_true, y_pred
    metrics.json       R2 / RMSE (train, val), best epoch, epochs run,
                       parameters, timing, GPU, versions, settings, scaler
"""

import csv
import json
import os
import platform
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import r2_score, mean_squared_error

from . import build_model, count_params


def set_seed(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def make_optimizer(impl, name, model, icfg):
    wd = icfg.get("weight_decay", 0.0) or 0.0
    lr = icfg["lr"]
    if impl == "B" and name == "hybrid":
        # separate learning rate for alpha, as in notebook Network_PI_vec / _ECB
        groups = [{"params": [model.alpha_raw], "lr": icfg["alpha_lr"]}]
        groups += [{"params": getattr(model, m).parameters(), "lr": lr}
                   for m in ("img_cnn", "img_fc", "tda_mlp", "trunk", "head_hd")]
        return torch.optim.Adam(groups, weight_decay=wd)
    return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)


def _forward(model, inputs, img, tda):
    if inputs == "img":
        out = model(img)
    elif inputs == "tda":
        out = model(tda)
    else:
        out = model(img, tda)
    if isinstance(out, tuple):          # B hybrid returns (prediction, alpha)
        return out[0], float(out[1].detach().reshape(-1)[0])
    return out, None


def _alpha(model):
    if hasattr(model, "alpha_raw"):
        return float(torch.sigmoid(model.alpha_raw.detach()).reshape(-1)[0])
    return None


@torch.no_grad()
def predict(model, inputs, img, tda, idx, batch=1024):
    model.eval()
    out = []
    for s in range(0, len(idx), batch):
        b = idx[s:s + batch]
        p, _ = _forward(model, inputs, img[b] if img is not None else None,
                        tda[b] if tda is not None else None)
        out.append(p.reshape(-1).float().cpu())
    return torch.cat(out).numpy().astype(np.float64)


def _write_progress(path, impl, descriptor, name, seed, epoch, max_epochs, best_epoch,
                    no_imp, patience, elapsed, history):
    """Current state of the running model, read by scripts/monitor_training.py."""
    state = {"implementation": impl, "descriptor": descriptor, "model": name, "seed": seed,
             "epoch": epoch, "max_epochs": max_epochs, "best_epoch": best_epoch,
             "epochs_without_improvement": no_imp, "patience": patience,
             "elapsed_seconds": round(elapsed, 1), "updated": time.time(),
             "val_mse": [round(h[2], 3) for h in history],
             "train_mse": [round(h[1], 3) for h in history]}
    tmp = path + ".tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(state, f)
        os.replace(tmp, path)
    except OSError:          # the monitor may be reading the file at that moment (Windows)
        pass


def train_one(impl, descriptor, name, seed, tcfg, data, out_dir, max_epochs=None, device=None,
              progress_file=None):
    """Train one model. ``data`` holds GPU tensors img, tda, y and index arrays
    train_idx, val_idx, plus regime / id arrays and scaler info.

    If ``progress_file`` is given, a small JSON with the current epoch, the
    validation curve and the elapsed time is rewritten after every epoch, so
    ``scripts/monitor_training.py`` can follow the run while it trains."""
    from importlib import import_module
    inputs = import_module(f"topobench.networks.models_{impl.lower()}").INPUTS[name]
    icfg = tcfg["implementations"][impl]
    sch = tcfg["schedule"]
    max_epochs = max_epochs or sch["max_epochs"]
    patience, min_delta = sch["patience"], sch.get("min_delta", 0.0)
    bs = tcfg["data"]["batch_size"]
    clip = icfg.get("grad_clip")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    set_seed(seed)
    model = build_model(impl, name, data["tda_dim"]).to(device)
    opt = make_optimizer(impl, name, model, icfg)
    loss_fn = nn.MSELoss()
    img, tda, y = data["img"], data["tda"], data["y"]
    if inputs == "img":
        tda = None
    if inputs == "tda":
        img = None
    tr = torch.as_tensor(data["train_idx"], device=device)
    va = torch.as_tensor(data["val_idx"], device=device)
    gen = torch.Generator(device=device); gen.manual_seed(seed)

    history, best, best_epoch, best_state, no_imp = [], float("inf"), 0, None, 0
    t_start = time.time()
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        perm = tr[torch.randperm(len(tr), generator=gen, device=device)]
        total = 0.0
        for s in range(0, len(perm), bs):
            b = perm[s:s + bs]
            opt.zero_grad()
            pred, _ = _forward(model, inputs, img[b] if img is not None else None,
                               tda[b] if tda is not None else None)
            loss = loss_fn(pred, y[b])
            loss.backward()
            if clip:
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            total += loss.item() * len(b)
        train_mse = total / len(perm)
        vp = torch.as_tensor(predict(model, inputs, img, tda, va), device=device, dtype=torch.float32)
        val_mse = float(((vp - y[va].reshape(-1)) ** 2).mean())
        if device.type == "cuda":
            torch.cuda.synchronize()
        history.append((epoch, train_mse, val_mse, time.time() - t0, _alpha(model)))
        if epoch == 1 or epoch % 10 == 0:
            print(f"    [{impl} {descriptor} {name} seed {seed}] epoch {epoch:3d}  "
                  f"train MSE {train_mse:10.1f}  val MSE {val_mse:10.1f}  "
                  f"best epoch {best_epoch if val_mse >= best - min_delta else epoch}  "
                  f"({time.time() - t_start:.0f} s)", flush=True)
        if val_mse < best - min_delta:
            best, best_epoch, no_imp = val_mse, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
        if progress_file:
            _write_progress(progress_file, impl, descriptor, name, seed, epoch, max_epochs,
                            best_epoch, no_imp, patience, time.time() - t_start, history)
        if no_imp >= patience:
            break
    train_seconds = time.time() - t_start

    model.load_state_dict(best_state)
    y_np = data["y_np"]
    p_tr = predict(model, inputs, img, tda, tr)
    p_va = predict(model, inputs, img, tda, va)
    t_tr, t_va = y_np[data["train_idx"]], y_np[data["val_idx"]]
    metrics = {
        "implementation": impl, "descriptor": descriptor, "model": name, "seed": seed,
        "r2_train": float(r2_score(t_tr, p_tr)), "r2_val": float(r2_score(t_va, p_va)),
        "rmse_train": float(np.sqrt(mean_squared_error(t_tr, p_tr))),
        "rmse_val": float(np.sqrt(mean_squared_error(t_va, p_va))),
        "best_epoch": best_epoch, "epochs_run": len(history),
        "stopped_early": len(history) < max_epochs,
        "best_val_mse": best, "alpha_final": _alpha(model),
        "parameters": count_params(model), "tda_dim": data["tda_dim"],
        "time": {"train_seconds": round(train_seconds, 1),
                 "mean_epoch_seconds": round(float(np.mean([h[3] for h in history])), 3)},
        "n_train": int(len(t_tr)), "n_val": int(len(t_va)),
        "settings": {"max_epochs": max_epochs, "patience": patience, "min_delta": min_delta,
                     "batch_size": bs, **icfg},
        "data": data.get("provenance", {}),
        "environment": {
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "python": platform.python_version(), "numpy": np.__version__,
            "platform": platform.platform()},
    }

    os.makedirs(out_dir, exist_ok=True)
    torch.save(best_state, os.path.join(out_dir, "weights.pt"))
    with open(os.path.join(out_dir, "history.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["epoch", "train_mse", "val_mse", "seconds", "alpha"])
        w.writerows(history)
    with open(os.path.join(out_dir, "predictions.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["regime", "id", "y_true", "y_pred"])
        for k, t, p in zip(data["val_idx"], t_va, p_va):
            w.writerow([data["regime"][k], data["id"][k], f"{t:.8g}", f"{p:.8g}"])
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics
