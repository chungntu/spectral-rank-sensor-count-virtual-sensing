"""Bergsøysund: one sensor per SSI-cov mode, the spectral-rank prediction and the number required in reconstruction
tests, per axis; and the supplementary SSI-cov stabilisation diagram (Fig. S1).

    python -X utf8 code/fig_berg_sensor_comparison.py
        -> figures/fig_berg_sensor_comparison.pdf, figS01_berg_ssi_poles.pdf
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import paper_style as ps
from figure_helpers import OUT, _poles

ROOT = Path(__file__).resolve().parents[1]
FIG = Path(__file__).resolve().parents[1] / "figures"
FIG.mkdir(exist_ok=True)
AXES = ("x", "y", "z")
N_CHANNELS = 14


def required_and_rank():
    """k* and rho_max per axis from the full grid k = 1..13 (berg_full_grid.py)."""
    k_need, rho = {}, {}
    for d in AXES:
        data = json.loads((ROOT / "results" / "berg_full_grid" / f"bergsoysund_{d}.json").read_text(encoding="utf-8"))
        k_need[d] = data["k_need"]["healthy_heldout|sig|tau=0.05"]
        rho[d] = data["rho_max"]["sig"]["0.01"]
    return k_need, rho


def comparison():
    data = json.loads((OUT / "berg_mac.json").read_text(encoding="utf-8"))
    k_need, rho = required_and_rank()
    series = [([data["n_ssi"][d] for d in AXES], ps.GREY, "One sensor per SSI-cov mode"),
              ([rho[d] for d in AXES], ps.BLUE, r"Spectral rank $\rho_{\max}$"),
              ([k_need[d] for d in AXES], ps.RUST, r"Required in reconstruction tests $k^*$")]
    x = np.arange(len(AXES))
    w = 0.24
    fig, ax = plt.subplots(figsize=(ps.WIDTH, 2.5))
    ax.axhline(N_CHANNELS, color=ps.INK, lw=0.8, ls=(0, (4, 2)), zorder=1)
    ps.note(ax, 2.5, N_CHANNELS + 0.5, f"{N_CHANNELS} channels per axis", ha="right", va="bottom", color=ps.INK)
    for i, (vals, color, label) in enumerate(series):
        bars = ax.bar(x + (i - 1) * (w + 0.02), vals, width=w, color=color, label=label, zorder=2)
        ax.bar_label(bars, padding=1.5, fontsize=ps.SMALL, color=ps.INK2)
    ax.set_xticks(x, ["Longitudinal (x)", "Lateral (y)", "Vertical (z)"])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, 25)
    ax.set_ylabel("Number of sensors")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.5)
    fig.savefig(FIG / "fig_berg_sensor_comparison.pdf")
    fig.savefig(FIG / "fig_berg_sensor_comparison.png", dpi=200)
    plt.close(fig)


def stabilisation():
    data = json.loads((OUT / "berg_mac.json").read_text(encoding="utf-8"))
    diagram = _poles("bergsoysund_x")
    modes = diagram["modes"]["B_standard"]
    assert len(modes) == data["n_ssi"]["x"]
    fig, ax = plt.subplots(figsize=(ps.WIDTH, 3.2))
    for stable, color, label, size in ((False, ps.LIGHT, "Other poles", 3), (True, ps.BLUE, "Stable poles", 6)):
        poles = [p for p in diagram["poles"] if p["B"] == stable]
        ax.scatter([p["f"] for p in poles], [p["order"] for p in poles], s=size, color=color, linewidths=0,
                   label=label, rasterized=True)
    top = max(p["order"] for p in diagram["poles"])
    ax.plot(modes, [top + 6] * len(modes), "|", color=ps.INK, ms=6, label=f"{len(modes)} identified modes")
    ax.set(xlim=diagram["band"], ylim=(0, top + 13), xlabel="Frequency [Hz]", ylabel="Model order")
    ax.legend(loc="lower right", ncol=3)
    fig.savefig(FIG / "fig_appendix_stabilisation.pdf")       # Appendix A, Figure A1 (no title; the caption is in LaTeX)
    ax.set_title("Figure S1. SSI-cov stabilisation diagram for Bergsøysund (x)")
    fig.savefig(FIG / "figS01_berg_ssi_poles.pdf")             # stand-alone version with its own title
    plt.close(fig)


def main():
    ps.apply()
    comparison()
    stabilisation()


if __name__ == "__main__":
    main()
