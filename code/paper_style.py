"""Common style for the published figures.


Every figure is saved at the LaTeX text width (A4, 1 in margins = 6.27 in) and included at \\linewidth, so the
font sizes below are the printed sizes. Colours carry one meaning throughout the paper:
  BLUE  prediction from spectral rank (selected bins, rank, rho_max, sensors in the layouts)
  RUST  reconstruction tests (errors on held-out records, required number k*)
  GREY  context (other bins, raw spectrum, mode count, structure members)
  INK   reference lines and text (targets, maxima)
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator

WIDTH = 6.27                 # inches, \textwidth of the paper
BLUE = "#165a9e"
RUST = "#a6491b"
GREY = "#8a8985"
LIGHT = "#d4d5d2"
INK = "#1d1d1b"
INK2 = "#55544f"
FONT = 8.0
SMALL = 7.0


def apply():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": FONT,
        "mathtext.fontset": "dejavusans",
        "axes.labelsize": FONT, "axes.titlesize": FONT, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlepad": 4, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "axes.edgecolor": GREY, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.labelsize": SMALL, "ytick.labelsize": SMALL, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "legend.fontsize": SMALL, "legend.frameon": False, "legend.handlelength": 1.6,
        "lines.linewidth": 1.3, "lines.markersize": 4,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def plain_log(axis):
    """Log axis labelled with plain numbers; tick density follows the span."""
    lo, hi = axis.get_view_interval()
    options = [(1.0, 3.0), (1.0, 2.0, 5.0), (1.0, 2.0, 3.0, 5.0), (1.0, 1.5, 2.0, 3.0, 5.0, 7.0)]
    subs = options[-1]
    for s in options:                       # the sparsest set that still gives at least four ticks in view
        ticks = [m * 10.0 ** e for e in range(int(np.floor(np.log10(lo))) - 1, int(np.ceil(np.log10(hi))) + 1) for m in s]
        if sum(lo <= t <= hi for t in ticks) >= 4:
            subs = s
            break
    axis.set_major_locator(LogLocator(base=10, subs=subs))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(FuncFormatter(lambda v, _: ""))


def note(ax, x, y, text, color=INK2, **kw):
    """Direct label in secondary ink (data coordinates)."""
    kw.setdefault("fontsize", SMALL)
    return ax.text(x, y, text, color=color, **kw)
