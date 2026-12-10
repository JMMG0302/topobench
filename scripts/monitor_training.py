"""Live monitor of a training session: progress, time per run and remaining time.

Run it in a second window while ``04_train.py`` is training. It reads the files
that the training writes (``results/runs/<impl>/_session.json``,
``_progress.json`` and each run's ``metrics.json``) and does not touch the
training itself, so it can be opened and closed at any moment.

The window shows
  1. one bar per finished run (minutes), coloured by model, with the mean;
  2. the validation curve of the run that is training now;
  3. done / total, elapsed time, estimated remaining time and finish time.
The same figure is saved to ``results/progress_<impl>.png`` at every refresh.

Examples
--------
    python scripts\\monitor_training.py --impl C             refresh every 30 s
    python scripts\\monitor_training.py --impl C --every 60
    python scripts\\monitor_training.py --impl C --once      print + save the figure once
"""
import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from topobench import config  # noqa: E402

COLORS = {"cnn": "#7f7f7f", "tda": "#1f77b4", "hybrid": "#ff7f0e",
          "pcnn": "#2ca02c", "pinet": "#d62728", "topocnn": "#9467bd"}


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def fmt(seconds):
    seconds = max(0, int(seconds))
    h, m = divmod(seconds // 60, 60)
    return f"{h} h {m:02d} min" if h else f"{m} min"


def collect(root, impl):
    session = read_json(os.path.join(root, impl, "_session.json"))
    if session is None:
        return None
    finished = []
    for d, m, s in session["jobs"]:
        met = read_json(os.path.join(root, impl, d, m, f"seed_{s}", "metrics.json"))
        if met:
            finished.append(met)
    progress = read_json(os.path.join(root, impl, "_progress.json"))
    if progress and any(f["descriptor"] == progress["descriptor"] and f["model"] == progress["model"]
                        and f["seed"] == progress["seed"] for f in finished):
        progress = None                          # that run has just finished
    return session, finished, progress


def estimate(session, finished, progress):
    """Remaining seconds = rest of the current run + mean time of a finished run
    of the same model (or of any run) x runs still waiting."""
    total = len(session["jobs"])
    by_model, all_t = {}, []
    for f in finished:
        t = f["time"]["train_seconds"]
        by_model.setdefault(f["model"], []).append(t); all_t.append(t)
    mean_all = sum(all_t) / len(all_t) if all_t else None

    def expected(model):
        v = by_model.get(model)
        return sum(v) / len(v) if v else mean_all

    done = {(f["descriptor"], f["model"], f["seed"]) for f in finished}
    remaining, unknown = 0.0, 0
    cur = None
    if progress:
        cur = (progress["descriptor"], progress["model"], progress["seed"])
        sec_epoch = progress["elapsed_seconds"] / max(progress["epoch"], 1)
        # at most: patience epochs without improvement, never beyond max_epochs
        left = min(progress["max_epochs"] - progress["epoch"],
                   progress["patience"] - progress["epochs_without_improvement"])
        worst = left * sec_epoch                 # stops at the latest after `left` more epochs
        exp = expected(progress["model"])
        remaining += worst if exp is None else min(max(exp - progress["elapsed_seconds"], sec_epoch), worst)
    for d, m, s in session["jobs"]:
        key = (d, m, s)
        if key in done or key == cur:
            continue
        e = expected(m)
        if e is None:
            unknown += 1
        else:
            remaining += e
    return total, len(done), remaining, unknown


def draw(fig, impl, session, finished, progress, est):
    total, ndone, remaining, unknown = est
    fig.clf()
    ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.6, 1]})

    mins = [f["time"]["train_seconds"] / 60 for f in finished]
    labels = [f"{f['model']}\n{f['seed']}" for f in finished]
    ax1.bar(range(len(mins)), mins, color=[COLORS.get(f["model"], "k") for f in finished])
    if mins:
        mean = sum(mins) / len(mins)
        ax1.axhline(mean, color="k", lw=1, ls="--")
        ax1.text(len(mins) - 0.5, mean, f" mean {mean:.1f} min", va="bottom", ha="right", fontsize=8)
    ax1.set_xticks(range(len(mins)))
    ax1.set_xticklabels(labels, fontsize=6, rotation=90)
    ax1.set_ylabel("training time per run (min)")
    ax1.set_title(f"Implementation {impl}: {ndone}/{total} runs finished")
    from matplotlib.patches import Patch
    ax1.legend(handles=[Patch(color=c, label=m) for m, c in COLORS.items()],
               fontsize=7, ncol=3, loc="upper left")

    if progress:
        v = progress["val_mse"]
        ax2.plot(range(1, len(v) + 1), v, color=COLORS.get(progress["model"], "k"), label="validation")
        ax2.plot(range(1, len(v) + 1), progress["train_mse"], color="0.6", lw=0.8, label="train")
        ax2.axvline(progress["best_epoch"], color="k", ls=":", lw=1)
        ax2.set_yscale("log")
        ax2.set_xlabel("epoch"); ax2.set_ylabel("MSE")
        ax2.legend(fontsize=7)
        ax2.set_title(f"now: {progress['descriptor']} {progress['model']} seed {progress['seed']}\n"
                      f"epoch {progress['epoch']}, best {progress['best_epoch']}, "
                      f"{progress['epochs_without_improvement']}/{progress['patience']} w/o improvement",
                      fontsize=9)
    else:
        ax2.text(0.5, 0.5, "no run training now" if ndone == total else "waiting for the next run",
                 ha="center", va="center"); ax2.set_axis_off()

    elapsed = time.time() - session["started"]
    if ndone == total:
        status = f"FINISHED  |  {total} runs  |  total {fmt(sum(f['time']['train_seconds'] for f in finished))} of training"
    else:
        finish = time.strftime("%H:%M", time.localtime(time.time() + remaining))
        extra = f" (+{unknown} runs without an estimate yet)" if unknown else ""
        status = (f"started {session['started_text']}  |  elapsed {fmt(elapsed)}  |  "
                  f"remaining ~{fmt(remaining)}{extra}  |  finish ~{finish}")
    fig.suptitle(status, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return status


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--impl", default="C")
    ap.add_argument("--every", type=int, default=30, help="refresh interval in seconds")
    ap.add_argument("--once", action="store_true", help="save the figure once and exit")
    ap.add_argument("--runs", default=None, help="runs folder (default results/runs)")
    args = ap.parse_args()

    import matplotlib
    if args.once:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = args.runs or os.path.join(config.REPO_ROOT, "results", "runs")
    png = os.path.join(config.REPO_ROOT, "results", f"progress_{args.impl}.png")
    fig = plt.figure(figsize=(12, 5))
    if not args.once:
        plt.ion(); plt.show(block=False)

    while True:
        data = collect(root, args.impl)
        if data is None:
            print(f"Waiting: {os.path.join(root, args.impl, '_session.json')} does not exist yet "
                  f"(start 04_train.py --impl {args.impl})")
        else:
            session, finished, progress = data
            est = estimate(session, finished, progress)
            status = draw(fig, args.impl, session, finished, progress, est)
            try:
                fig.savefig(png, dpi=110)
            except OSError:
                pass
            print(time.strftime("%H:%M:%S"), "|", f"{est[1]}/{est[0]} runs", "|", status)
            if est[1] == est[0] and not args.once:
                print("All runs finished. Close the window to exit.")
                plt.ioff(); plt.show(); return
        if args.once:
            return
        plt.pause(args.every)
        if not plt.fignum_exists(fig.number):
            return


if __name__ == "__main__":
    main()
