"""Figure of the four structures and their sensor layouts (sensor locations).

(a) LUMO lattice mast: elevation (x-z projection of the public FE deck), the nine biaxial measurement levels ML1-ML9.
(b) Bergsoysund floating bridge: plan, seven pontoons, the 14 triaxial accelerometers (north and south of each pontoon).
(c) Route 345: plan of the instrumented span, five stringers S1-S5, diaphragm lines, the 30 dual-axis accelerometers
    (A14, excluded for saturation, drawn open).
(d) Hell Bridge Test Arena: plan of the 58 vertical accelerometers (AG on the truss walls, AL on the deck),
    channel AL03 and the shaker positions P1 and P2.
A key panel explains the symbols.

Geometry sources (self-drawn, no third-party figure is reused):
  LUMO        - TL5 parser of the public Abaqus deck `lumo_fem_healthy.inp` (legs, braces, ML node sets)
  Bergsoysund - channel positions stored in the data file (attrs['position']) and pontoon centres of the modal model
  Route 345   - channel positions stored in the data file; stringer and diaphragm stations as in TL4
  HBTA        - sensor coordinates of the physical edge list of TL1; shaker stations of TL3 (P1 at x = 7 m, P2 at x = 0)

Output: figures/fig_structures.{pdf,png}
"""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import loaders
import paper_style as ps
from paper_style import INK, INK2

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "structures"
LAYOUT = json.loads((OUT / "layout.json").read_text(encoding="utf-8"))

SENS = ps.BLUE        # sensors
STRUCT = ps.GREY      # main members
LIGHT = ps.LIGHT      # secondary members
FS = ps.SMALL         # annotation size
SHAKER_X = {"P1": 7.0, "P2": 0.0}
TITLE = dict(pad=4)
MS = 4.6              # sensor marker size


def axes_key(ax, x, y, L, labels=("x", "y")):
    """Pair of arrows giving the axis directions of a plan or elevation, in data units."""
    for (dx, dy), lab in zip(((L, 0), (0, L)), labels):
        ax.annotate("", xy=(x + dx, y + dy), xytext=(x, y),
                    arrowprops=dict(arrowstyle="-|>", lw=0.8, color=INK2, mutation_scale=7))
        ax.text(x + dx * 1.25, y + dy * 1.25, lab, ha="center", va="center", fontsize=FS, color=INK2)


def scale_bar(ax, x, y, length, label):
    ax.plot([x, x + length], [y, y], color=INK, lw=1.4, solid_capstyle="butt")
    ax.annotate(label, (x + length / 2, y), xytext=(0, -3), textcoords="offset points", ha="center", va="top", fontsize=FS, color=INK2)


def lumo(ax):
    c = np.asarray(LAYOUT["coords"])
    for (a, b), leg in zip(LAYOUT["elements"], LAYOUT["legs"]):
        ax.plot([c[a, 0], c[b, 0]], [c[a, 2], c[b, 2]], color=STRUCT if leg else LIGHT, lw=1.1 if leg else 0.45, zorder=1)
    for name, idx in LAYOUT["levels"].items():
        ax.plot(c[idx, 0], c[idx, 2], "o", color=SENS, ms=MS, mec="white", mew=0.5, zorder=3)
        ax.text(c[idx, 0] + 0.35, c[idx, 2], name, ha="left", va="center", fontsize=FS, color=INK2)
    ax.set_aspect("equal")
    ax.set_xlim(c[:, 0].min() - 0.6, c[:, 0].max() + 1.9)
    ax.set_ylim(-0.3, 9.7)
    ax.set_ylabel("Height [m]")
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_title("(a) LUMO mast", **TITLE)
    ax.annotate("Elevation;\n9 levels,\nx and y", (0, 0), xycoords="axes fraction", xytext=(4, -6),
                textcoords="offset points", ha="left", va="top", fontsize=FS, color=INK2)


def bergsoysund(ax):
    inv = loaders.berg_inventory()
    names = np.array(inv["names"]); n_ok = np.array(inv["n_ok"])
    i = np.flatnonzero(n_ok == 42)[0]
    with h5py.File(loaders.BERG_H5, "r") as f:
        g = f[names[i]]["acceleration"]
        sensors = sorted(g.keys())
        xyz = np.array([loaders._parse_position(g[s].attrs["position"]) for s in sensors])
    pont = loaders.berg_modal()["coords"]
    mid = np.array([(xyz[2 * k] + xyz[2 * k + 1]) / 2 for k in range(7)])
    p = np.polyfit(mid[:, 0], mid[:, 1], 2)
    xs = np.linspace(-420, 420, 200)
    ax.plot(xs, np.polyval(p, xs), color=STRUCT, lw=1.6, zorder=1)
    for k, (x, y, _) in enumerate(pont):
        ax.add_patch(plt.Rectangle((x - 18, y - 12), 36, 24, facecolor="#eeeeea", edgecolor=STRUCT, lw=0.7, zorder=0))
        ax.text(x, y - 17, str(k + 1), ha="center", va="top", fontsize=FS, color=INK2)
    ax.plot(xyz[:, 0], xyz[:, 1], "o", color=SENS, ms=MS, mec="white", mew=0.5, zorder=3)
    n4, s4 = xyz[sensors.index("4N")], xyz[sensors.index("4S")]
    ax.text(n4[0] + 26, n4[1] + 8, "N", fontsize=FS, color=INK2, va="center")
    ax.text(s4[0] + 26, s4[1] - 8, "S", fontsize=FS, color=INK2, va="center")
    for xa in (-420, 420):
        ax.plot([xa, xa], [np.polyval(p, xa) - 10, np.polyval(p, xa) + 10], color=INK2, lw=1.4)
    ax.text(-420, np.polyval(p, -420) + 14, "abutment", ha="center", va="bottom", fontsize=FS, color=INK2)
    ax.text(420, np.polyval(p, 420) + 14, "abutment", ha="center", va="bottom", fontsize=FS, color=INK2)
    scale_bar(ax, 230, -80, 100, "100 m")
    axes_key(ax, 60, -95, 35)
    ax.set_aspect("equal")
    ax.set_xlim(-440, 440); ax.set_ylim(-105, 22)
    ax.axis("off")
    ax.set_title("(b) Bergsøysund bridge", **TITLE)


def route345(ax):
    pos = {}
    with h5py.File(loaders.ROUTE345_H5, "r") as f:
        g = f["baseline_1"]["acceleration"]["test_1"]
        for n in g.keys():
            pos[n] = tuple(np.asarray(g[n].attrs["position"], dtype=float)[:2])
    L, B = 13.72, 8.52
    for k, y in enumerate((0.0, 2.13, 4.26, 6.39, 8.52)):
        ax.plot([0, L], [y, y], color=STRUCT, lw=1.4, zorder=1)
        ax.text(L + 0.3, y, f"S{k + 1}", ha="left", va="center", fontsize=FS, color=INK2)
    for x in (0.0, 6.86, 13.72):
        ax.plot([x, x], [0, B], color=LIGHT, lw=1.0, zorder=1)
    for n, (x, y) in pos.items():
        if n == "A14":
            ax.plot(x, y, "o", mfc="white", mec=SENS, ms=MS, mew=1.1, zorder=3)
        else:
            ax.plot(x, y, "o", color=SENS, ms=MS, mec="white", mew=0.5, zorder=3)
    scale_bar(ax, 0, -1.2, 5, "5 m")
    axes_key(ax, 9.6, -2.8, 1.1)
    ax.set_aspect("equal")
    ax.set_xlim(-0.6, L + 1.6); ax.set_ylim(-3.2, B + 0.7)
    ax.axis("off")
    ax.set_title("(c) Route 345, instrumented span", **TITLE)


def hbta(ax):
    xyz = LAYOUT["hbta"]
    xs = [v[0] for v in xyz.values()]
    x0, x1 = min(xs) - 1.8, max(xs) + 1.8
    for y in (-2.25, 2.25):
        ax.plot([x0, x1], [y, y], color=STRUCT, lw=1.6, zorder=1)
    for x in np.arange(-14.0, 14.1, 3.5):
        ax.plot([x, x], [-2.25, 2.25], color=LIGHT, lw=0.8, zorder=1)
    for n, (x, y, z) in xyz.items():
        deck = not n.startswith("AG")
        mk = "s" if deck else "o"
        ax.plot(x, y, mk, color=SENS, ms=MS * (0.75 if deck else 1.0), mec="white", mew=0.4, zorder=3)
    for name, x in SHAKER_X.items():
        ax.plot(x, 3.2, marker="v", color=INK, ms=6, zorder=4)
        ax.text(x, 3.8, name, ha="center", va="bottom", fontsize=FS, color=INK)
    ax.text(x1 + 0.3, 2.25, "north truss", ha="left", va="center", fontsize=FS, color=INK2)
    ax.text(x1 + 0.3, -2.25, "south truss", ha="left", va="center", fontsize=FS, color=INK2)
    scale_bar(ax, -15.5, -3.6, 5, "5 m")
    axes_key(ax, 12.5, -5.3, 1.2)
    ax.set_aspect("equal")
    ax.set_xlim(x0 - 0.3, x1 + 4.8); ax.set_ylim(-5.8, 5.0)
    ax.axis("off")
    ax.set_title("(d) Hell Bridge Test Arena (HBTA)", **TITLE)


def key(ax):
    h = [Line2D([], [], ls="none", marker="o", color=SENS, mec="white", mew=0.5, ms=MS, label="Accelerometer used"),
         Line2D([], [], ls="none", marker="o", mfc="white", mec=SENS, mew=1.1, ms=MS, label="Accelerometer excluded (saturated)"),
         Line2D([], [], ls="none", marker="s", color=SENS, mec="white", mew=0.4, ms=MS * 0.75, label="Deck accelerometer (HBTA)"),
         Line2D([], [], ls="none", marker="v", color=INK, ms=6, label="Shaker positions P1, P2"),
         Line2D([], [], color=STRUCT, lw=1.6, label="Main members, deck axis"),
         Line2D([], [], color=LIGHT, lw=1.0, label="Cross members, diaphragms")]
    ax.legend(handles=h, loc="center left", frameon=False, fontsize=FS, handlelength=1.6, borderaxespad=0, labelspacing=0.7)
    ax.axis("off")


def main():
    ps.apply()
    out = Path(__file__).resolve().parents[1] / "figures"
    out.mkdir(exist_ok=True)
    fig = plt.figure(figsize=(ps.WIDTH, 5.6))
    gs = fig.add_gridspec(3, 3, width_ratios=[0.2, 0.44, 0.36], height_ratios=[0.6, 1.05, 0.85], wspace=0.14, hspace=0.32)
    a = fig.add_subplot(gs[:, 0]); b = fig.add_subplot(gs[0, 1:]); c = fig.add_subplot(gs[1, 1])
    k = fig.add_subplot(gs[1, 2]); d = fig.add_subplot(gs[2, 1:])
    lumo(a); bergsoysund(b); route345(c); hbta(d); key(k)
    a.set_anchor("N"); b.set_anchor("N")
    fig.savefig(out / "fig_structures.pdf")
    fig.savefig(out / "fig_structures.png", dpi=200)
    print("written", out / "fig_structures.pdf")


if __name__ == "__main__":
    main()
