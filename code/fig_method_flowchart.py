"""Workflow of the method (Section 2): prediction from spectral rank and reconstruction tests on the same split.

    python -X utf8 code/fig_method_flowchart.py   -> figures/fig_method_flowchart.pdf (+ .png)
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from figure_helpers import INK, MUTED, RANK_SELECTED, style

PRED_EDGE, PRED_FILL = RANK_SELECTED, "#e7eff8"
TEST_EDGE, TEST_FILL = "#a6491b", "#f7ece5"
DATA_EDGE, DATA_FILL = MUTED, "#f2f2f0"

W, H = 4.0, 0.66           # step box width and height (axis units)
XL, XR = 2.15, 6.85        # centres of the two columns
X_HO = 9.4               # centre of the held-out records box
Y_DATA, Y_TITLE = 7.85, 7.08
YS = [6.3, 5.3, 4.3, 3.3]  # rows of the four steps
Y_CMP = 1.95
FONT = 8.0


def box(ax, x, y, text, edge, fill, w=W, h=H):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                linewidth=0.9, edgecolor=edge, facecolor=fill))
    ax.text(x, y, text, ha="center", va="center", fontsize=FONT, color=INK, linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, color=INK):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=9))


def line(ax, xs, ys, color=INK):
    ax.plot(xs, ys, color=color, lw=0.9, solid_capstyle="butt")


def main():
    style()
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.set(xlim=(0, 10), ylim=(1.5, 8.25))
    ax.axis("off")

    # data
    box(ax, (XL + XR) / 2, Y_DATA, "Training records (healthy structure, all $n$ channels)", DATA_EDGE, DATA_FILL, w=6.0)
    box(ax, X_HO, Y_DATA, "Held-out\nrecords", DATA_EDGE, DATA_FILL, w=1.15)

    # column titles
    for x, title, color in ((XL, "Prediction (Section 2.1)", PRED_EDGE), (XR, "Reconstruction tests (Section 2.2)", TEST_EDGE)):
        ax.text(x, Y_TITLE, title, ha="center", va="center", fontsize=8.4, color=color, fontweight="bold")

    left = ["Cross-spectral density matrix $S(f)$\n(Welch averaging)",
            "Noise floor $\\sigma^2(f)$ removed\nfrom the eigenvalues",
            "Spectral rank $\\rho_\\varepsilon(f)$ in each bin\n(eigenvalues $\\geq$ 1 % of trace)",
            "Maximum over the bins carrying\n90 % of the energy: $\\rho_{\\max}$"]
    right = ["Greedy sensor selection\nfor each network size $k$",
             "Multi-lag FIR filter fitted\non the training records",
             "Omitted channels reconstructed\non held-out records: NMSE$_s$",
             "Smallest $k$ with median\nNMSE$_s \\leq$ 5 %: $k^*$"]
    for i, (a, b) in enumerate(zip(left, right)):
        box(ax, XL, YS[i], a, PRED_EDGE, PRED_FILL)
        box(ax, XR, YS[i], b, TEST_EDGE, TEST_FILL)
        if i:
            arrow(ax, XL, YS[i - 1] - H / 2, XL, YS[i] + H / 2, PRED_EDGE)
            arrow(ax, XR, YS[i - 1] - H / 2, XR, YS[i] + H / 2, TEST_EDGE)

    # training records feed both columns; the line breaks around the column titles
    for x, c in ((XL, PRED_EDGE), (XR, TEST_EDGE)):
        line(ax, [x, x], [Y_DATA - H / 2, Y_TITLE + 0.2])
        arrow(ax, x, Y_TITLE - 0.2, x, YS[0] + H / 2, c)

    # held-out records enter the third test step from the right
    line(ax, [X_HO, X_HO], [Y_DATA - H / 2, YS[2]])
    arrow(ax, X_HO, YS[2], XR + W / 2, YS[2], TEST_EDGE)

    # comparison
    box(ax, (XL + XR) / 2, Y_CMP, "Predicted vs. required number of sensors:  $|\\rho_{\\max} - k^*| \\leq 1$?",
        INK, "#ffffff", w=6.9)
    for x, c in ((XL, PRED_EDGE), (XR, TEST_EDGE)):
        arrow(ax, x, YS[-1] - H / 2, x, Y_CMP + H / 2, c)

    out = Path(__file__).resolve().parents[1] / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "fig_method_flowchart.pdf")
    fig.savefig(out / "fig_method_flowchart.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
