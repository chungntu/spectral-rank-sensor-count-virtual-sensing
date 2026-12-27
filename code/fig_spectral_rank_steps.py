"""Spectral rank and the predicted number of sensors for one case of each structure (one figure, four cases).

Each case has an energy panel (selected bins in blue carry 90 % of the band energy, other bins grey) above a rank
panel (spectral rank of the selected bins, dashed line and label at rho_max). Saved spectra only, no re-run.

    python -X utf8 code/fig_spectral_rank_steps.py   -> figures/fig_rank_steps.pdf
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

import paper_style as ps
from figure_helpers import _case

CASES = [("bergsoysund_y", "(a) Bergsøysund, lateral"), ("lumo_x", "(b) LUMO, x axis"),
         ("route345_y_foldA", "(c) Route 345, lateral"), ("hbta_z_allUDS", "(d) HBTA, vertical, both shaker positions")]


def draw(ax_e, ax_r, case, title, left, bottom):
    d = _case(case)
    f = np.asarray(d["f"])
    energy = np.asarray(d["lam_sig"]).sum(axis=1)
    sel = np.asarray(d["mask_sig"], dtype=bool)
    rank = np.asarray(d["rho_sig"]["0.01"])
    rmax = int(rank[sel].max())
    edges = np.r_[f[0] - (f[1] - f[0]) / 2, (f[:-1] + f[1:]) / 2, f[-1] + (f[-1] - f[-2]) / 2]
    rel = energy / energy.max()

    ax_e.stairs(rel, edges, fill=True, color=ps.LIGHT, lw=0)
    ax_e.stairs(np.where(sel, rel, 0), edges, fill=True, color=ps.BLUE, lw=0)
    ax_e.set_ylim(0, 1.05)
    ax_e.set_yticks([0, 0.5, 1])
    ax_e.set_title(title)
    ax_e.tick_params(labelbottom=False)

    ax_r.hlines(rank[sel], edges[:-1][sel], edges[1:][sel], color=ps.BLUE, lw=2.2, zorder=3)
    ax_r.axhline(rmax, color=ps.INK, lw=0.8, ls=(0, (4, 2)), zorder=2)
    ax_r.set_ylim(0, rmax + 1.6)
    ax_r.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))

    idx = np.flatnonzero(sel)
    lo, hi = max(f[0], edges[idx[0]]), min(f[-1], edges[idx[-1] + 1])
    pad = max(0.10 * np.log(hi / lo), np.log(1.1))
    for ax in (ax_e, ax_r):
        ax.set_xscale("log")
        ax.set_xlim(max(f[0], lo * np.exp(-pad)), min(f[-1], hi * np.exp(pad)))
    ps.plain_log(ax_r.xaxis)
    ps.plain_log(ax_e.xaxis)
    x_lab = ax_r.get_xlim()[1]
    ps.note(ax_r, x_lab, rmax + 0.25, rf"$\rho_{{\max}}$ = {rmax}", ha="right", va="bottom", color=ps.INK)
    if left:
        ax_e.set_ylabel("Relative\nenergy")
        ax_r.set_ylabel("Spectral\nrank")
    if bottom:
        ax_r.set_xlabel("Frequency [Hz]")
    return rmax


def main():
    ps.apply()
    fig = plt.figure(figsize=(ps.WIDTH, 5.0))
    gs = fig.add_gridspec(5, 2, height_ratios=[0.8, 1.0, 0.42, 0.8, 1.0], hspace=0.12, wspace=0.16)
    for i, (case, title) in enumerate(CASES):
        r0 = 0 if i < 2 else 3
        col = i % 2
        ax_e = fig.add_subplot(gs[r0, col])
        ax_r = fig.add_subplot(gs[r0 + 1, col], sharex=ax_e)
        rmax = draw(ax_e, ax_r, case, title, left=col == 0, bottom=i >= 2)
        print(case, "rho_max", rmax)
    out = Path(__file__).resolve().parents[1] / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "fig_rank_steps.pdf")
    fig.savefig(out / "fig_rank_steps.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
