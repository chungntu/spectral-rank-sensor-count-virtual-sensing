"""Plot time-blocked reconstruction and subspace capture."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import paper_style as ps  # noqa: E402

RES = ROOT / "results" / "robustness"


FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)


def make_fig_berg_timeblock():
    ps.apply()
    d = json.loads((RES / "berg_timeblock_full.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(ps.WIDTH, 2.35), sharey=True)
    titles = {"x": "(a) Longitudinal ($x$)", "y": "(b) Lateral ($y$)", "z": "(c) Vertical ($z$)"}

    for idx, ax_key in enumerate(("x", "y", "z")):
        ax = axes[idx]
        info = d["axes"][ax_key]
        curve = info["curve"]
        ks = [c["k"] for c in curve]
        raw = [100.0 * c["nmse_all"] for c in curve]
        adj = [100.0 * c["nmse_sig"] for c in curve]
        rho = info["rho_train"]
        k_raw = info["k_raw"]
        k_adj = info["k_sig_train_adj"]

        ax.axhline(5.0, color=ps.INK, lw=0.75, ls=(0, (4, 2)), zorder=1)
        ax.axvline(rho, color=ps.BLUE, lw=0.95, ls=(0, (1.5, 1.5)), zorder=1)

        # Semantic colours matching Figure 4: RUST = noise-adjusted NMSE_s, GREY = raw pooled NMSE
        ax.plot(ks, raw, "--s", color=ps.GREY, ms=3.0, lw=1.15, mfc="white", mew=0.9,
                label="Raw pooled NMSE", zorder=3)
        ax.plot(ks, adj, "-o", color=ps.RUST, ms=3.2, lw=1.25,
                label="Noise-adjusted $\\mathrm{NMSE}_s$", zorder=4)

        # Open highlight markers at k*_raw and k*_adj (matching Figure 4 style)
        ax.plot(k_raw, raw[k_raw - 1], "s", ms=6.6, mfc="none", mec=ps.GREY, mew=1.25, zorder=5)
        ax.plot(k_adj, adj[k_adj - 1], "o", ms=7.0, mfc="none", mec=ps.RUST, mew=1.3, zorder=6)

        ax.set_title(titles[ax_key])
        ax.set_xticks([1, 3, 5, 7, 9, 11, 13])
        ax.set_xlim(0.5, 13.5)
        ax.set_ylim(-1.0, 34.5)
        ax.set_xlabel("Retained sensors $k$")
        if idx == 0:
            ax.set_ylabel("Median error on late test\nrecords [%]")

        # Direct labels placed strictly in open white space (never crossing the vertical rho_max line)
        if rho >= 9:
            ps.note(ax, rho - 0.35, 32.8, f"$\\rho_{{\\max}} = {rho}$", ha="right", va="top", color=ps.BLUE)
            ps.note(ax, rho - 0.35, 23.0, f"$k^*_{{\\mathrm{{adj}}}} = {k_adj}$", ha="right", va="top", color=ps.RUST)
            ps.note(ax, rho - 0.35, 18.2, f"$k^*_{{\\mathrm{{raw}}}} = {k_raw}$", ha="right", va="top", color=ps.INK2)
        else:
            ps.note(ax, rho + 0.35, 32.8, f"$\\rho_{{\\max}} = {rho}$", ha="left", va="top", color=ps.BLUE)
            ps.note(ax, rho + 0.35, 23.0, f"$k^*_{{\\mathrm{{adj}}}} = {k_adj}$", ha="left", va="top", color=ps.RUST)
            ps.note(ax, rho + 0.35, 18.2, f"$k^*_{{\\mathrm{{raw}}}} = {k_raw}$", ha="left", va="top", color=ps.INK2)

        if idx == 2:
            ps.note(ax, 13.3, 5.8, "5 % target", ha="right", va="bottom", color=ps.INK)

    handles, labels = axes[0].get_legend_handles_labels()
    # Put Noise-adjusted first in legend to match visual hierarchy
    fig.legend([handles[1], handles[0]], [labels[1], labels[0]],
               loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2, frameon=False, fontsize=ps.SMALL)
    fig.tight_layout(w_pad=0.75)
    fig.savefig(FIG / "fig_berg_timeblock.pdf")
    fig.savefig(FIG / "fig_berg_timeblock.png", dpi=220)
    plt.close(fig)
    print(f"Saved -> {FIG / 'fig_berg_timeblock.pdf'}")


def make_fig_subspace_capture():
    ps.apply()
    d = json.loads((RES / "subspace_conditioning.json").read_text(encoding="utf-8"))
    by = d["bergsoysund_y"]
    pb = by["per_bin"]
    f = np.array(pb["f"])
    smin = np.array(pb["smin"])
    cap = 100.0 * np.array(pb["capture"])
    rnd = by["random_20_median"]

    order = np.argsort(f)
    f, smin, cap = f[order], smin[order], cap[order]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(ps.WIDTH, 2.85), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.15]})

    # Minimalist band delineation: subtle tint on Band 2 only + thin vertical dividers
    for ax in (ax1, ax2):
        ax.axvspan(0.41, 0.52, color="#f4f4f2", zorder=0)
        ax.axvline(0.41, color=ps.LIGHT, lw=0.6, zorder=1)
        ax.axvline(0.52, color=ps.LIGHT, lw=0.6, zorder=1)

    for flo, fhi, blab in [(0.295, 0.41, "Band 1 ($r \\leq 6$)"), (0.41, 0.52, "Band 2 ($r \\leq 7$)"), (0.52, 0.635, "Band 3 ($r \\leq 7$)")]:
        ps.note(ax1, 0.5 * (flo + fhi), 99.48, blab, ha="center", va="center", color=ps.INK2)

    # Panel (a): per-bin signal capture (%) — clean direct label strictly above dashed line and right of divider
    l_g, = ax1.plot(f, cap, "o", color=ps.BLUE, ms=3.0, label="Greedy layout ($k = \\rho_{\\max} = 7$)", zorder=3)
    l_r = ax1.axhline(100.0 * rnd["cap_energy_weighted"], color=ps.GREY, lw=0.95, ls="--",
                      label="Random layouts (20 draws)", zorder=2)
    ps.note(ax1, 0.634, 100.0 * rnd["cap_energy_weighted"] + 0.08,
            f"random median: {100 * rnd['cap_energy_weighted']:.1f} %", ha="right", va="bottom", color=ps.INK2)
    ax1.set_ylim(98.45, 100.28)
    ax1.set_ylabel("Signal capture [%]")
    ax1.set_title("(a) Per-bin signal capture")

    # Panel (b): smallest singular value — direct labels strictly in open white space (x > 0.52)
    ax2.plot(f, smin, "o", color=ps.BLUE, ms=3.0, zorder=3)
    l_u = ax2.axhline(1.0 / np.sqrt(2.0), color=ps.INK, lw=0.75, ls=":",
                      label="Uniform reference $\\sqrt{7/14} \\approx 0.707$", zorder=2)
    ax2.axhline(rnd["smin_p10"], color=ps.GREY, lw=0.95, ls="--", zorder=2)
    ps.note(ax2, 0.634, 0.56, "$\\sigma_{\\min} \\in [0.689, 0.701]$", ha="right", va="top", color=ps.BLUE)
    ps.note(ax2, 0.634, 0.04, f"random 10th pct.: {rnd['smin_p10']:.3f}", ha="right", va="bottom", color=ps.INK2)
    ax2.set_ylim(-0.05, 0.82)
    ax2.set_xlim(0.285, 0.64)
    ax2.set_xlabel("Frequency [Hz]")
    ax2.set_ylabel("$\\sigma_{\\min}(U_{r,A}(f))$")
    ax2.set_title("(b) Smallest singular value")

    fig.legend([l_g, l_r, l_u],
               ["Greedy layout ($k = \\rho_{\\max} = 7$)", "Random layouts (20 draws)", "Uniform ref. $\\sqrt{7/14} \\approx 0.707$"],
               loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=3, frameon=False, fontsize=ps.SMALL, columnspacing=1.2)
    fig.tight_layout(h_pad=0.55)
    fig.savefig(FIG / "fig_subspace_capture.pdf")
    fig.savefig(FIG / "fig_subspace_capture.png", dpi=220)
    plt.close(fig)
    print(f"Saved -> {FIG / 'fig_subspace_capture.pdf'}")


if __name__ == "__main__":
    make_fig_berg_timeblock()
    make_fig_subspace_capture()
