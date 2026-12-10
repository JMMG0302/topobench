"""Figure: connectivity convention and filtration (Section 5.3).

Uses the same functions as the released descriptors
(topobench.descriptors.common: manhattan_distance, persistence_diagrams,
euler_characteristic) on a small hand-made image, so the figure shows exactly
what the code does:

  (a) binary image: conductive pixels (1) in black. Three cases of the
      (4, 8) convention are marked:
        A  closed ring           -> 1 component, 1 hole
        B  ring with a corner gap -> 1 component, NO hole (the background
           escapes diagonally: background is 8-connected)
        C  two pixels touching only at a corner -> 2 components
           (material is 4-connected)
  (b) Manhattan (taxicab) distance to the conductive phase = filtration value
  (c) persistence diagram (H0, H1) from GUDHI, vertex-based cubical complex
  (d-g) sublevel sets {distance <= t}, t = 0..3, drawn as the cubical complex
      (vertices = pixels, edges = 4-neighbour pairs, squares = full 2 x 2
      blocks) with beta0, beta1 and chi = V - E_h - E_v + F (Eq. 25)

    python scripts\\fig_connectivity_filtration.py
Output: results/figures/connectivity_filtration.png and .pdf
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from topobench import config  # noqa: E402
from topobench.descriptors.common import (manhattan_distance, persistence_diagrams,  # noqa: E402
                                          euler_characteristic)

N = 14


def toy_image():
    b = np.zeros((N, N), dtype=np.uint8)
    # A: closed 3 x 3 ring (one hole)
    b[1:4, 1:4] = 1; b[2, 2] = 0
    # B: 3 x 3 ring with its top-left corner removed (no hole under (4, 8))
    b[1:4, 8:11] = 1; b[2, 9] = 0; b[1, 8] = 0
    # C: two pixels touching only at a corner (two components)
    b[8, 2] = 1; b[9, 3] = 1
    # D: two pixels two cells apart (merge during the filtration)
    b[9, 8] = 1; b[9, 11] = 1
    # E: L-shaped pieces that enclose a hole during the filtration
    b[6, 6] = b[6, 7] = 1
    b[12, 6] = b[12, 7] = 1
    return b


def betti_at(h0, h1, t):
    b0 = 1 + int(((h0[:, 0] <= t) & (h0[:, 1] > t)).sum())   # + the essential class
    b1 = int(((h1[:, 0] <= t) & (h1[:, 1] > t)).sum())
    return b0, b1


def draw_complex(ax, dist, t, cmap, vmax):
    """Pixels coloured by filtration value, with the cubical complex on top."""
    m = dist <= t
    shown = np.where(m, dist, np.nan)
    ax.imshow(np.ones_like(dist), cmap="gray", vmin=0, vmax=1)
    ax.imshow(shown, cmap=cmap, vmin=-0.5, vmax=vmax + 0.5, interpolation="nearest")
    ys, xs = np.nonzero(m)
    for i, j in zip(*np.nonzero(m[:-1, :-1] & m[:-1, 1:] & m[1:, :-1] & m[1:, 1:])):
        ax.add_patch(__import__("matplotlib").patches.Rectangle(
            (j, i), 1, 1, fc="#F0B45A", ec="none", alpha=0.25, zorder=2))
    for i, j in zip(*np.nonzero(m[:, :-1] & m[:, 1:])):
        ax.plot([j, j + 1], [i, i], color="#B23A1E", lw=1.6, zorder=3)
    for i, j in zip(*np.nonzero(m[:-1, :] & m[1:, :])):
        ax.plot([j, j], [i, i + 1], color="#B23A1E", lw=1.6, zorder=3)
    ax.scatter(xs, ys, s=14, c="k", zorder=4)


def grid(ax):
    ax.set_xticks(np.arange(-0.5, N, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, N, 1), minor=True)
    ax.grid(which="minor", color="0.85", lw=0.5)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    ax.set_xlim(-0.5, N - 0.5); ax.set_ylim(N - 0.5, -0.5)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    b = toy_image()
    dist = manhattan_distance(b)
    h0, h1 = persistence_diagrams(dist)
    vmax = 3
    from matplotlib.colors import ListedColormap
    steps = ["#111111", "#2B6CB0", "#6FA8DC", "#C9E1F6"]            # t = 0, 1, 2, 3
    cmap = ListedColormap(steps)
    cmap_d = ListedColormap(steps + ["#FFFFFF"])

    fig = plt.figure(figsize=(16, 9.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1], hspace=0.32, wspace=0.28)

    # (a) binary image
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(1 - b, cmap="gray", vmin=0, vmax=1)
    grid(ax)
    for txt, (y, x) in {"A": (0.0, 2.0), "B": (0.0, 9.0), "C": (7.1, 2.6), "D": (8.1, 9.5),
                        "E": (5.1, 6.5)}.items():
        ax.text(x, y, txt, ha="center", va="center", fontsize=12, fontweight="bold", color="#C0392B",
                bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec="#C0392B"))
    ax.set_title("(a) Binary image (black = conductive, 1)", fontsize=11, loc="left")

    # (b) distance map
    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(np.minimum(dist, vmax + 1), cmap=cmap_d, vmin=-0.5, vmax=vmax + 1.5)
    for i in range(N):
        for j in range(N):
            ax.text(j, i, f"{int(dist[i, j])}", ha="center", va="center", fontsize=7,
                    color="white" if dist[i, j] <= 1 else "k")
    grid(ax)
    ax.set_title("(b) Filtration value = Manhattan distance", fontsize=11, loc="left")

    # (c) persistence diagram
    ax = fig.add_subplot(gs[0, 2])
    top = max(h0[:, 1].max() if len(h0) else 1, h1[:, 1].max() if len(h1) else 1) + 0.6
    ax.plot([-0.3, top], [-0.3, top], color="0.6", lw=1)
    for h, c, mk, lab, dx in ((h0, "#1f77b4", "o", "H$_0$ (components merge)", -0.07),
                              (h1, "#d62728", "s", "H$_1$ (holes fill)", 0.07)):
        if len(h):
            pts, cnt = np.unique(h, axis=0, return_counts=True)
            ax.scatter(pts[:, 0] + dx, pts[:, 1], c=c, marker=mk, s=70,
                       edgecolor="k", lw=0.6, label=f"{lab}: {len(h)} bars", zorder=3)
            for (bx, dy), n in zip(pts, cnt):
                if n > 1:
                    ax.text(bx + dx + (0.12 if dx > 0 else -0.12), dy, f"×{n}", fontsize=9,
                            ha="left" if dx > 0 else "right", va="center", color=c)
    ax.annotate("ring A", (0.07, 1), (0.45, 1.45), fontsize=8.5, color="#d62728",
                arrowprops=dict(arrowstyle="-", color="#d62728", lw=0.8))
    ax.annotate("hole closed by E\n(born t = 2)", (2.07, 3), (2.25, 1.75), fontsize=8.5, color="#d62728",
                arrowprops=dict(arrowstyle="-", color="#d62728", lw=0.8))
    ax.set_xlim(-0.7, top); ax.set_ylim(-0.3, top)
    ax.set_xlabel("birth (distance)"); ax.set_ylabel("death (distance)")
    ax.set_aspect("equal"); ax.legend(fontsize=9, loc="lower right")
    ax.set_title("(c) Persistence diagram (GUDHI)", fontsize=11, loc="left")

    # convention box
    ax = fig.add_subplot(gs[0, 3]); ax.set_axis_off()
    b0, b1 = betti_at(h0, h1, 0)
    ax.text(0, 1, (
        "Convention (vertex-based cubical complex)\n"
        "• vertex = pixel\n"
        "• edge = two 4-neighbour pixels\n"
        "• square = full 2 × 2 block\n"
        "⇒ conductive 4-connected,\n    holes 8-connected\n"
        "• no padding: background touching\n   the border is not a hole\n\n"
        "χ = V − E$_h$ − E$_v$ + F  (Eq. 25)\n"
        "χ = β$_0$ − β$_1$\n\n"
        f"At t = 0:  A → 1 comp., 1 hole\n"
        f"           B → 1 comp., 0 holes\n"
        f"           C → 2 comp.\n"
        f"           total β$_0$ = {b0}, β$_1$ = {b1}"),
        va="top", ha="left", fontsize=10.5, family="DejaVu Sans", linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.6", fc="#F7F7F7", ec="0.6"))

    # (d-g) sublevel sets
    for k, t in enumerate(range(4)):
        ax = fig.add_subplot(gs[1, k])
        draw_complex(ax, dist, t, cmap, vmax)
        grid(ax)
        m = dist <= t
        b0, b1 = betti_at(h0, h1, t)
        chi = euler_characteristic(m)
        ax.set_title(f"({'defg'[k]}) t = {t}:  β$_0$ = {b0},  β$_1$ = {b1},  χ = {chi}", fontsize=11, loc="left")
        assert chi == b0 - b1, "Euler-Poincare check failed"
        if t == 0:
            for txt, (y, x) in {"A": (0.0, 2.0), "B": (0.0, 9.0), "C": (7.1, 2.6)}.items():
                ax.text(x, y, txt, ha="center", va="center", fontsize=10, fontweight="bold",
                        color="#C0392B")
            ax.set_xlabel("B: open corner, background escapes diagonally ⇒ no hole\n"
                          "C: corner contact only, no edge ⇒ 2 components",
                          fontsize=9, color="#C0392B")

    handles = [Patch(fc=steps[t], ec="k", lw=0.4,
                     label="conductive (t = 0)" if t == 0 else f"added at t = {t}") for t in range(vmax + 1)]
    handles += [Line2D([], [], marker="o", color="k", ls="", ms=4, label="vertex"),
                Line2D([], [], color="#B23A1E", lw=1.6, label="edge (4-neighbours)"),
                Patch(fc="#F0B45A", alpha=0.5, label="square (full 2×2 block)")]
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=9.5, frameon=False,
               bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("Connectivity convention and sublevel filtration used by all descriptors",
                 fontsize=15, fontweight="bold", y=0.98)

    out = os.path.join(config.REPO_ROOT, "results", "figures")
    os.makedirs(out, exist_ok=True)
    stem = os.path.join(out, "connectivity_filtration")
    fig.savefig(stem + ".png", dpi=200, bbox_inches="tight")
    fig.savefig(stem + ".pdf", bbox_inches="tight")
    print("Saved", stem + ".png / .pdf")
    print("H0 bars:", h0.tolist()); print("H1 bars:", h1.tolist())


if __name__ == "__main__":
    main()
