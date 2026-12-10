"""Stage 4: results figure (Fig. S1) and table (Table 2) from the training runs.

Figure: four zoomed panels (HYBRID, PCNN, PINET, TOPO) with the CNN-only
baseline as a dashed line, and one full-scale panel for the descriptor-only
models (TDA). Each bar is the mean over the five seeds found in
``results/runs``; the error bar is one sample standard deviation (ddof = 1).
Bars below the zoomed range are drawn as hatched stubs with their value in red.

Table: same layout as Table 2 of the paper (vectorization blocks, models sorted
by R2, CNN-only baseline last), mean ± std.

Outputs
    results/figures/results_r2.png and .pdf   (results_rmse.* with --metric rmse)
    results/tables/results_summary.csv

    python scripts\\05_plot_results.py
    python scripts\\05_plot_results.py --metric rmse
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from topobench import config  # noqa: E402

# descriptor folder -> (implementation, label in the figure), in figure order
DESCRIPTORS = [("PI_IMG", "C", "PI_IMG"), ("ECB", "B", "ECB"), ("PL", "A", "PL"),
               ("SV", "A", "SV"), ("PI_VEC", "B", "PI_VEC"), ("ECC", "A", "ECC")]
TABLE_ORDER = ["PI_IMG", "ECB", "PL", "SV", "PI_VEC", "ECC"]
PANELS = [("hybrid", "HYBRID", "#0033CC"), ("pcnn", "PCNN", "#996633"),
          ("pinet", "PINET", "#00B050"), ("topocnn", "TOPO", "#7030A0")]
MODEL_LABEL = {"hybrid": "HYBRID", "pcnn": "PCNN", "pinet": "PINET", "topocnn": "TOPO", "tda": "TDA"}
TDA_COLOR, CNN_COLOR = "#FF0000", "#FFFF00"
BASELINE_IMPL = "A"


def load_runs(root):
    runs = {}
    for f in glob.glob(os.path.join(root, "*", "*", "*", "seed_*", "metrics.json")):
        with open(f) as fh:
            m = json.load(fh)
        runs.setdefault((m["implementation"], m["descriptor"], m["model"]), []).append(m)
    return runs


def stats(runs, key, metric):
    ms = runs.get(key, [])
    if not ms:
        return None
    v = np.array([m[f"{metric}_val"] for m in ms])
    return {"mean": v.mean(), "std": v.std(ddof=1) if len(v) > 1 else 0.0, "n": len(v)}


def write_table(runs, path):
    impl_of = {d: i for d, i, _ in DESCRIPTORS}
    rows = []
    for d in TABLE_ORDER:
        block = []
        for m in ("hybrid", "topocnn", "pinet", "pcnn", "tda"):
            r, e = stats(runs, (impl_of[d], d, m), "r2"), stats(runs, (impl_of[d], d, m), "rmse")
            if r:
                block.append((r["mean"], [d, MODEL_LABEL[m], f"{r['mean']:.5f} ± {r['std']:.5f}",
                                          f"{e['mean']:.2f} ± {e['std']:.2f}"]))
        rows += [row for _, row in sorted(block, key=lambda t: -t[0])]
    r, e = stats(runs, (BASELINE_IMPL, "CNN", "cnn"), "r2"), stats(runs, (BASELINE_IMPL, "CNN", "cnn"), "rmse")
    if r:
        rows.append(["-", "CNN", f"{r['mean']:.5f} ± {r['std']:.5f}", f"{e['mean']:.2f} ± {e['std']:.2f}"])
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["Vectorization", "Model", "R2 (mean ± std)", "RMSE (mean ± std)"])
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metric", choices=["r2", "rmse"], default="r2")
    ap.add_argument("--runs", default=None, help="runs folder (default results/runs)")
    ap.add_argument("--out", default=None, help="output folder (default results)")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = args.runs or os.path.join(config.REPO_ROOT, "results", "runs")
    out = args.out or os.path.join(config.REPO_ROOT, "results")
    runs = load_runs(root)
    metric = args.metric
    is_r2 = metric == "r2"
    dec = 4 if is_r2 else 2
    base = stats(runs, (BASELINE_IMPL, "CNN", "cnn"), metric)

    os.makedirs(os.path.join(out, "tables"), exist_ok=True)
    write_table(runs, os.path.join(out, "tables", "results_summary.csv"))

    # zoom range of the four fusion panels
    vals = [s for p, _, _ in PANELS for d, i, _ in DESCRIPTORS if (s := stats(runs, (i, d, p), metric))]
    if base:
        vals.append(base)
    if is_r2:
        good = [s for s in vals if s["mean"] > 0.95]
        lo = np.floor((min(s["mean"] - s["std"] for s in good) - 0.001) / 0.002) * 0.002
        hi = max(np.ceil((max(s["mean"] + s["std"] for s in good) + 0.003) / 0.002) * 0.002, lo + 0.012)
    else:
        good = [s for s in vals if s["mean"] < 100]
        lo = 0.0
        hi = np.ceil(max(s["mean"] + s["std"] for s in good) * 1.15 / 5) * 5
    span = hi - lo

    labels = ["CNN"] + [lab for _, _, lab in DESCRIPTORS]
    fig = plt.figure(figsize=(26, 9.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[4.3, 1], wspace=0.09)
    ax = fig.add_subplot(gs[0])
    axt = fig.add_subplot(gs[1])
    width, gap = 0.8, 1.6
    stubs = []

    def bar(axis, x, s, color, lo_, span_, zoom):
        if s is None:
            return
        below = zoom and ((s["mean"] < lo_) if is_r2 else (s["mean"] > lo_ + span_))
        if below:
            h = 0.03 * span_
            y0 = lo_ if is_r2 else lo_ + span_ - h
            axis.bar(x, h, width, bottom=y0, color=color, edgecolor="k", lw=0.6, hatch="///")
            axis.text(x, (lo_ + h + 0.04 * span_) if is_r2 else lo_ + span_ * 0.5,
                      f"{s['mean']:.{dec}f}\n±{s['std']:.{dec}f} " + ("↓" if is_r2 else "↑"),
                      rotation=90, ha="center", va="bottom", fontsize=8.5, fontweight="bold",
                      color="#CC0000", linespacing=0.95)
            stubs.append(s)
            return
        axis.bar(x, s["mean"] - lo_, width, bottom=lo_, color=color, edgecolor="k", lw=0.6)
        axis.errorbar(x, s["mean"], yerr=s["std"], color="k", capsize=3, lw=1.1, capthick=1.1)
        axis.text(x, s["mean"] + s["std"] + 0.012 * span_, f"{s['mean']:.{dec}f}\n±{s['std']:.{dec}f}",
                  rotation=90, ha="center", va="bottom", fontsize=8.5, fontweight="bold", linespacing=0.95)

    # four fusion panels
    xt, xl, stub_txt = [], [], []
    for p, (model, title, color) in enumerate(PANELS):
        x0 = p * (len(labels) + gap)
        bar(ax, x0, base, CNN_COLOR, lo, span, True)
        for j, (d, impl, lab) in enumerate(DESCRIPTORS, start=1):
            s = stats(runs, (impl, d, model), metric)
            n_before = len(stubs)
            bar(ax, x0 + j, s, color, lo, span, True)
            if len(stubs) > n_before:
                stub_txt.append(f"{title}: {lab} {s['mean']:.{dec}f} ± {s['std']:.{dec}f}")
        xt += [x0 + j for j in range(len(labels))]; xl += labels
        ax.text(x0 + (len(labels) - 1) / 2, hi - 0.06 * span, title, ha="center", va="center",
                fontsize=17, fontweight="bold", color="white",
                bbox=dict(boxstyle="square,pad=0.3", fc=color, ec="k", lw=2))
        if p:
            ax.axvline(x0 - gap / 2 - 0.5, color="0.7", ls="--", lw=1)
    if base:
        ax.axhline(base["mean"], color="0.25", ls="--", lw=1.6, zorder=0)
    ax.set_xlim(-0.7, xt[-1] + 0.7)
    ax.set_ylim(lo, hi)
    ax.set_xticks(xt); ax.set_xticklabels(xl, rotation=90, fontsize=11)
    name = "R²" if is_r2 else "RMSE (validation)"
    ax.set_ylabel(f"{name}  (zoomed: {lo:.3f} – {hi:.3f})" if is_r2 else name, fontsize=13)
    ax.grid(axis="y", color="0.92"); ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)

    # TDA panel, full scale
    tvals = []
    bar(axt, 0, base, CNN_COLOR, 0.0, 1.15 if is_r2 else 1, False)
    for j, (d, impl, lab) in enumerate(DESCRIPTORS, start=1):
        s = stats(runs, (impl, d, "tda"), metric)
        if s:
            tvals.append(s["mean"] + s["std"])
        bar(axt, j, s, TDA_COLOR, 0.0, 1.15 if is_r2 else 1, False)
    thi = 1.15 if is_r2 else max(tvals + [1]) * 1.25
    if base:
        axt.axhline(base["mean"], color="0.25", ls="--", lw=1.6, zorder=0)
    axt.set_ylim(0.0, thi)
    axt.set_xlim(-0.7, len(labels) - 0.3)
    axt.set_xticks(range(len(labels))); axt.set_xticklabels(labels, rotation=90, fontsize=11)
    axt.set_ylabel(f"{name}  (full scale)" if is_r2 else name, fontsize=13)
    axt.text((len(labels) - 1) / 2, thi * 0.95, "TDA", ha="center", va="center", fontsize=17,
             fontweight="bold", color="white", bbox=dict(boxstyle="square,pad=0.3", fc=TDA_COLOR, ec="k", lw=2))
    axt.grid(axis="y", color="0.92"); axt.set_axisbelow(True)
    for s_ in ("top", "right"):
        axt.spines[s_].set_visible(False)

    fig.suptitle(f"CNN hybrid results — {name} by architecture and vectorization (mean ± std over 5 seeds)",
                 fontsize=17, fontweight="bold", y=0.98)
    notes = []
    if stub_txt:
        notes.append("Hatched stubs (" + ("↓" if is_r2 else "↑") + ") = value outside the zoomed range ("
                     + "; ".join(stub_txt) + ").")
    if base:
        notes.append(f"Dashed line: CNN-only baseline, {name} = {base['mean']:.{dec}f} ± {base['std']:.{dec}f}.")
    notes.append("Error bars: ±1 standard deviation across seeds 42–46 (same 80/20 split).")
    fig.text(0.05, 0.015, "\n".join(notes), fontsize=10.5, color="0.15", va="bottom")
    fig.subplots_adjust(left=0.05, right=0.99, top=0.91, bottom=0.25)

    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    stem = os.path.join(out, "figures", f"results_{metric}")
    fig.savefig(stem + ".png", dpi=200)
    fig.savefig(stem + ".pdf")
    print("Saved", stem + ".png / .pdf and", os.path.join(out, "tables", "results_summary.csv"))


if __name__ == "__main__":
    main()
