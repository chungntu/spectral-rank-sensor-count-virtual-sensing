"""Eigenvalues of the cross-spectral density matrix, the noise floor, and what removing the floor does to the spectral
rank. Case: Route 345, lateral axis, fold A training records (rho_max 13 raw, 6 with the floor removed).

Same estimator as run_analysis.analyse(): welch_csd (Hann, 50 % overlap), noise floor = median of the smaller half of the
eigenvalues per bin, energetic bins = 90 % of the energy, rank at eps = 1e-2.

    python -X utf8 code/fig_noise_floor.py   -> figures/fig_noise_floor.pdf
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import loaders
import paper_style as ps
from spectral_fir import energy_mask, noise_floor, signal_spectrum, spectral_eigs_vecs, spectral_rank, welch_csd
from run_analysis import CFG

ROOT = Path(__file__).resolve().parents[1]
EPS = 1e-2


def main():
    ps.apply()
    cfg = CFG["route345"]
    xy, names, recs = loaders.load_route345()
    train = [r["Y"]["y"] for r in recs if r["state"] == "baseline_1"]
    f, S, nseg = welch_csd(train, cfg["fs"], cfg["nperseg"], cfg["band"])
    lam, V = spectral_eigs_vecs(S)
    floor = noise_floor(lam)
    _, lam_s = signal_spectrum(lam, V, floor)
    mask_raw, mask_s = energy_mask(lam), energy_mask(lam_s)
    r_raw, r_s = spectral_rank(lam, EPS), spectral_rank(lam_s, EPS)
    rmax_raw, rmax_s = int(r_raw[mask_raw].max()), int(r_s[mask_s].max())
    assert (rmax_raw, rmax_s) == (13, 6), (rmax_raw, rmax_s)

    fig, (a, b) = plt.subplots(2, 1, figsize=(ps.WIDTH, 4.3), sharex=True, gridspec_kw=dict(hspace=0.22))

    # (a) eigenvalues, floor and counting threshold
    for i in range(lam.shape[1]):
        lead = i < rmax_s
        a.semilogy(f, np.maximum(lam[:, i], 1e-14), color=ps.INK2 if lead else ps.LIGHT, lw=0.8 if lead else 0.5,
                   zorder=2 if lead else 1)
    thr = floor + EPS * lam_s.sum(axis=1)
    a.semilogy(f, floor, color=ps.INK, lw=1.2, ls=(0, (4, 2)), zorder=4, label=r"Noise floor $\sigma^2(f)$")
    a.semilogy(f, thr, color=ps.BLUE, lw=1.3, zorder=4, label=r"Rank threshold ($\sigma^2$ + 1 % of signal trace)")
    a.semilogy([], [], color=ps.INK2, lw=0.8, label=r"Eigenvalues $\lambda_i(f)$")
    a.set_ylim(np.percentile(lam[:, -1], 1) * 0.5, lam[:, 0].max() * 60)   # headroom for the legend
    a.set_ylabel("Eigenvalue of $S(f)$")
    a.set_title("(a) Cross-spectral eigenvalues")
    a.legend(loc="upper left", ncol=3, bbox_to_anchor=(0.0, 1.0), columnspacing=1.2)

    # (b) rank in the energetic bins, which alone define rho_max
    b.plot(f[mask_raw], r_raw[mask_raw], "s", color=ps.GREY, ms=3, zorder=2, label="Noise floor not removed")
    b.plot(f[mask_s], r_s[mask_s], "o", color=ps.BLUE, ms=3.2, zorder=3, label="Noise floor removed")
    for v, c in ((rmax_raw, ps.GREY), (rmax_s, ps.BLUE)):
        b.axhline(v, color=c, lw=0.8, ls=(0, (4, 2)), zorder=1)
        ps.note(b, f[-1], v + 0.3, rf"$\rho_{{\max}}$ = {v}", ha="right", va="bottom", color=c)
    b.set_xlim(f[0], f[-1])
    b.set_ylim(0, 15.5)
    b.set_yticks([0, 5, 10, 15])
    b.set_xlabel("Frequency [Hz]")
    b.set_ylabel(r"Spectral rank $\rho_\varepsilon(f)$")
    b.set_title("(b) Spectral rank in the selected bins")
    b.legend(loc="upper left", ncol=2)

    out = Path(__file__).resolve().parents[1] / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "fig_noise_floor.pdf")
    fig.savefig(out / "fig_noise_floor.png", dpi=200)
    plt.close(fig)
    print("written", out / "fig_noise_floor.pdf")


if __name__ == "__main__":
    main()
