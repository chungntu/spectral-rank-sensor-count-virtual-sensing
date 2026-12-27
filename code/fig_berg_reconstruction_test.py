"""Reconstruction tests for the lateral axis of Bergsøysund: median noise-adjusted pooled error against the number of
retained sensors (full grid k = 1..13 from berg_full_grid.py), with the 5 % target and the spectral-rank prediction.

    python -X utf8 code/fig_berg_reconstruction_test.py   -> figures/fig_berg_reconstruction_test.pdf
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

import paper_style as ps
from figure_helpers import _case

ROOT = Path(__file__).resolve().parents[1]
TARGET = 5.0


def main():
    ps.apply()
    full = ROOT / "results" / "berg_full_grid" / "bergsoysund_y.json"
    data = json.loads(full.read_text(encoding="utf-8")) if full.exists() else _case("bergsoysund_y")
    rows = sorted((r for r in data["rows"] if r["method"] == "greedy"), key=lambda r: r["k"])
    k = [r["k"] for r in rows]
    err = [100 * r["groups"]["healthy_heldout"]["nmse_sig"] for r in rows]
    i_req = next(i for i, e in enumerate(err) if e <= TARGET)
    rho = data["rho_max"]["sig"]["0.01"]

    fig, ax = plt.subplots(figsize=(ps.WIDTH, 2.6))
    ax.axhline(TARGET, color=ps.INK, lw=0.8, ls=(0, (4, 2)), zorder=1)
    ps.note(ax, k[-1] + 0.4, TARGET + 0.6, "5 % target", ha="right", va="bottom", color=ps.INK)
    ax.axvline(rho, color=ps.BLUE, lw=1.0, ls=(0, (1.5, 1.5)), zorder=1)
    ps.note(ax, rho + 0.15, 30, f"spectral rank\n$\\rho_{{\\max}}$ = {rho}", ha="left", va="top", color=ps.BLUE)
    ax.plot(k, err, "-o", color=ps.RUST, ms=4, zorder=3)
    ax.plot(k[i_req], err[i_req], "o", ms=8, mfc="white", mec=ps.RUST, mew=1.4, zorder=4)
    ps.note(ax, k[i_req - 1] + 0.15, err[i_req - 1] + 1.0, f"{err[i_req - 1]:.2f} %", ha="left", va="bottom")
    ps.note(ax, k[i_req] - 0.3, 1.6, f"$k^*$ = {k[i_req]} ({err[i_req]:.2f} %)", ha="right", va="center",
            color=ps.RUST)
    ax.set_xticks(k)
    ax.set_xlim(0.5, k[-1] + 0.5)
    ax.set_ylim(0, max(err) * 1.05)
    ax.set_xlabel("Number of retained sensors $k$")
    ax.set_ylabel("Median error on held-out\nrecords [%]")
    FIG = ROOT / "figures"
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "fig_berg_reconstruction_test.pdf")
    fig.savefig(FIG / "fig_berg_reconstruction_test.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
