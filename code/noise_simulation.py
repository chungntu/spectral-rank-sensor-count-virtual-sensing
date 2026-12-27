"""Direct test of the noise-floor assumption.

Tests how:
  (a) homogeneous white noise (baseline),
  (b) unequal/heterogeneous channel noise (10x and 100x variance spread across channels),
  (c) spatially correlated noise (Toeplitz correlation gamma^{|i-j|}, gamma in {0.3, 0.6, 0.8}),
  (d) common-mode (rank-1) spatially correlated noise (e.g. shared electrical/environmental interference)
affect BOTH:
  - the estimated spectral rank rho_max (vs noise-free true rank rho_true),
  - the estimated noise floor / noise share eta_hat (vs true noise share eta_true),
  - the realized noise-adjusted error NMSE_s and resulting k* on independent noisy test realizations!

Outputs are written ONLY inside results/robustness/.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from spectral_fir import (  # noqa: E402
    energy_mask,
    greedy_sensors,
    noise_floor,
    noise_share,
    signal_spectrum,
    spectral_eigs_vecs,
    spectral_rank,
)

OUT = ROOT / "results" / "robustness"
OUT.mkdir(parents=True, exist_ok=True)

F = np.linspace(0.5, 20.0, 200)
EPS = 1e-2
TAU = 0.05


def build_structure(n: int, m: int, q: int, rng: np.random.Generator, zeta: float = 0.02):
    fm = np.sort(rng.uniform(1.0, 18.0, m))
    Phi = rng.standard_normal((n, m))
    Gam = rng.standard_normal((m, q))
    w = 2 * np.pi * F[:, None]
    wm = 2 * np.pi * fm[None, :]
    H = 1.0 / (wm ** 2 - w ** 2 + 2j * zeta * wm * w)
    T = np.einsum("nm,fm,mq->fnq", Phi, H, Gam)
    S_true = np.einsum("fnq,fpq->fnp", T, T.conj())
    return T, S_true


def make_noise_cov(n: int, mean_sig_var: float, noise_rel: float, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Return Hermitian PSD noise covariance matrix Sigma_N (n, n) with tr(Sigma_N) == n * noise_rel * mean_sig_var."""
    base = noise_rel * mean_sig_var
    if kind == "white_homog":
        Sigma = base * np.eye(n)
    elif kind == "het_10x":
        d = np.logspace(-0.5, 0.5, n)[rng.permutation(n)]
        d = d / d.mean() * base
        Sigma = np.diag(d)
    elif kind == "het_100x":
        d = np.logspace(-1.0, 1.0, n)[rng.permutation(n)]
        d = d / d.mean() * base
        Sigma = np.diag(d)
    elif kind.startswith("toeplitz_"):
        gamma = float(kind.split("_")[1])
        idx = np.arange(n)
        Sigma = base * (gamma ** np.abs(idx[:, None] - idx[None, :]))
    elif kind == "common_mode_50pct":
        # 50% spatially white + 50% rank-1 common-mode noise across all channels
        u = np.ones((n, 1)) / np.sqrt(n)
        Sigma = 0.5 * base * np.eye(n) + 0.5 * (n * base) * (u @ u.T)
    else:
        raise ValueError(kind)
    return Sigma


def wiener_test_error(S_train_noisy: np.ndarray, S_test_true: np.ndarray, Sigma_N: np.ndarray, A: list[int], ridge: float = 1e-6) -> float:
    """Exact frequency-domain Wiener filter fitted on noisy training spectrum S_train_noisy,
    evaluated on independent noisy test data with spectrum S_test_true + Sigma_N.
    Returns all-channel raw NMSE = sum_f E[||y_O - W(f) y_A||^2] / sum_f tr(S_test_true + Sigma_N).
    """
    Fn, n, _ = S_train_noisy.shape
    A_arr = np.asarray(A, int)
    O_arr = np.array([i for i in range(n) if i not in set(A)], int)
    if len(O_arr) == 0:
        return 0.0
    S_test = S_test_true + Sigma_N[None, :, :]
    tot_energy = np.trace(S_test, axis1=1, axis2=2).real.sum()

    SAA_tr = S_train_noisy[:, A_arr][:, :, A_arr]
    SOA_tr = S_train_noisy[:, O_arr][:, :, A_arr]
    k = len(A_arr)
    trA = np.trace(SAA_tr, axis1=1, axis2=2).real
    SAA_reg = SAA_tr + (ridge * trA / k)[:, None, None] * np.eye(k)[None] + 1e-30 * np.eye(k)[None]
    # W(f) = S_OA S_AA^{-1} -> solve SAA^T W^T = SOA^T, or directly W = (solve(SAA^H, SOA^H))^H
    # Since SAA is Hermitian, SAA^H = SAA
    W = np.linalg.solve(SAA_reg, SOA_tr.conj().transpose(0, 2, 1)).conj().transpose(0, 2, 1)  # (Fn, |O|, k)

    SOO_te = S_test[:, O_arr][:, :, O_arr]
    SOA_te = S_test[:, O_arr][:, :, A_arr]
    SAA_te = S_test[:, A_arr][:, :, A_arr]
    # E_O(f) = tr(SOO_te - W SOA_te^H - SOA_te W^H + W SAA_te W^H)
    err_tr = (
        np.einsum("fii->f", SOO_te).real
        - 2.0 * np.einsum("foa,foa->f", W, SOA_te.conj()).real
        + np.einsum("foa,fab,fob->f", W, SAA_te, W.conj()).real
    )
    return float(max(err_tr.sum(), 0.0) / tot_energy)


def wiener_signal_err_noisy_input(
    S_train_noisy: np.ndarray, S_test_true: np.ndarray, Sigma_N: np.ndarray, A: list[int], ridge: float = 1e-6
) -> float:
    """True clean-signal estimation error E[||s_O - W(s_A + n_A)||^2] / tr(S_test_true)
    when the noisy-trained Wiener filter is applied to noisy test measurements y_A = s_A + n_A.
    Matches the target quantity of Eq. (8) (retaining input-noise amplification W Sigma_{N,AA} W^H
    while excluding omitted-channel output noise n_O).
    """
    Fn, n, _ = S_train_noisy.shape
    A_arr = np.asarray(A, int)
    O_arr = np.array([i for i in range(n) if i not in set(A)], int)
    if len(O_arr) == 0:
        return 0.0
    tot_sig = np.trace(S_test_true, axis1=1, axis2=2).real.sum()

    SAA_tr = S_train_noisy[:, A_arr][:, :, A_arr]
    SOA_tr = S_train_noisy[:, O_arr][:, :, A_arr]
    k = len(A_arr)
    trA = np.trace(SAA_tr, axis1=1, axis2=2).real
    SAA_reg = SAA_tr + (ridge * trA / k)[:, None, None] * np.eye(k)[None] + 1e-30 * np.eye(k)[None]
    W = np.linalg.solve(SAA_reg, SOA_tr.conj().transpose(0, 2, 1)).conj().transpose(0, 2, 1)

    SOO = S_test_true[:, O_arr][:, :, O_arr]
    SOA = S_test_true[:, O_arr][:, :, A_arr]
    SAA_plus_N = S_test_true[:, A_arr][:, :, A_arr] + Sigma_N[None, :, :][:, A_arr][:, :, A_arr]
    err_tr = (
        np.einsum("fii->f", SOO).real
        - 2.0 * np.einsum("foa,foa->f", W, SOA.conj()).real
        + np.einsum("foa,fab,fob->f", W, SAA_plus_N, W.conj()).real
    )
    return float(max(err_tr.sum(), 0.0) / tot_sig)


def run_trial(n: int, m: int, q: int, K: int, noise_rel: float, kind: str, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    T, S_true = build_structure(n, m, q, rng, zeta=0.02)
    mean_sig_var = float(np.trace(S_true, axis1=1, axis2=2).real.mean() / n)
    Sigma_N = make_noise_cov(n, mean_sig_var, noise_rel, kind, rng)
    # Cholesky / eig sqrt of Sigma_N
    ew, ev = np.linalg.eigh(Sigma_N)
    L_N = ev * np.sqrt(np.maximum(ew, 0.0))[None, :]

    # Generate K complex-Gaussian training segments
    Fn = len(F)
    Fz = (rng.standard_normal((K, Fn, q)) + 1j * rng.standard_normal((K, Fn, q))) / np.sqrt(2)
    Z_n = (rng.standard_normal((K, Fn, n)) + 1j * rng.standard_normal((K, Fn, n))) / np.sqrt(2)
    N_seg = np.einsum("ij,kfj->kfi", L_N, Z_n)
    Y = np.einsum("fnq,kfq->kfn", T, Fz) + N_seg
    S_hat = np.einsum("kfn,kfp->fnp", Y, Y.conj()) / K

    # Estimate floor, signal spectrum, rank exactly as in the paper
    lam, V = spectral_eigs_vecs(S_hat)
    floor = noise_floor(lam)
    S_s, lam_s = signal_spectrum(lam, V, floor)
    mask_s = energy_mask(lam_s, 0.90)
    rho_hat = int(spectral_rank(lam_s, EPS)[mask_s].max())

    # True noise-free spectral rank on true energetic bins
    lam_t, _ = spectral_eigs_vecs(S_true)
    mask_t = energy_mask(lam_t, 0.90)
    rho_true = int(spectral_rank(lam_t, EPS)[mask_t].max())

    # True vs estimated noise share eta
    tr_true = float(np.trace(S_true, axis1=1, axis2=2).real.sum())
    tr_noise = float(Fn * np.trace(Sigma_N).real)
    eta_true = tr_noise / (tr_true + tr_noise)
    eta_hat = noise_share(floor, lam, n)

    # Greedy sensor selection on S_s (as in paper)
    greedy_order, _ = greedy_sensors(S_s, mask_s, n - 1)
    # Evaluate realized raw and noise-adjusted NMSE on independent noisy test distribution (S_true + Sigma_N)
    # and true clean-signal reconstruction error both on noisy inputs y_A = s_A + n_A (k_true_noisyin, matching Eq. 8)
    # and on noiseless inputs s_A (k_true_sig)
    k_sig, k_raw, k_true_sig, k_true_noisyin = None, None, None, None
    err_at_rho = {}
    for k in range(1, n):
        A = greedy_order[:k]
        nmse_raw = wiener_test_error(S_hat, S_true, Sigma_N, A)
        eta_O = noise_share(floor, lam, n - k)
        nmse_sig_est = max(nmse_raw - eta_O, 0.0) / max(1.0 - eta_hat, 1e-12)
        nmse_sig_true = wiener_test_error(S_hat, S_true, np.zeros_like(Sigma_N), A)
        nmse_sig_noisyin = wiener_signal_err_noisy_input(S_hat, S_true, Sigma_N, A)
        if k_raw is None and nmse_raw <= TAU:
            k_raw = k
        if k_sig is None and nmse_sig_est <= TAU:
            k_sig = k
        if k_true_sig is None and nmse_sig_true <= TAU:
            k_true_sig = k
        if k_true_noisyin is None and nmse_sig_noisyin <= TAU:
            k_true_noisyin = k
        if k == rho_hat:
            err_at_rho = dict(
                nmse_raw=nmse_raw,
                nmse_sig_est=nmse_sig_est,
                nmse_sig_true=nmse_sig_true,
                nmse_sig_noisyin=nmse_sig_noisyin,
            )

    return dict(
        n=n, m=m, q=q, K=K, noise_rel=noise_rel, kind=kind, seed=seed,
        rho_true=rho_true, rho_hat=rho_hat, rho_diff=rho_hat - rho_true,
        eta_true=eta_true, eta_hat=eta_hat, eta_ratio=eta_hat / max(eta_true, 1e-12),
        k_sig=k_sig, k_raw=k_raw, k_true_sig=k_true_sig, k_true_noisyin=k_true_noisyin,
        within_1_sig=(k_sig is not None and abs(rho_hat - k_sig) <= 1),
        within_1_true=(k_true_sig is not None and abs(rho_hat - k_true_sig) <= 1),
        within_1_noisyin=(k_true_noisyin is not None and abs(rho_hat - k_true_noisyin) <= 1),
        err_at_rho=err_at_rho,
    )


def main():
    kinds = [
        "white_homog",
        "het_10x",
        "het_100x",
        "toeplitz_0.3",
        "toeplitz_0.6",
        "toeplitz_0.8",
        "common_mode_50pct",
    ]
    n, m, K = 14, 20, 300
    qs = (2, 4, 6)
    noise_levels = (0.02, 0.08)   # 2% (low, like Bergsoysund y/HBTA) and 8% (high, like Route 345 y / Bergsoysund timeblock)
    n_seeds = 10

    all_rows = []
    summary = {}
    for noise_rel in noise_levels:
        print(f"\n================ NOISE LEVEL = {100*noise_rel:.0f}% (n={n}, m={m}, K={K}) ================")
        summary[str(noise_rel)] = {}
        for kind in kinds:
            rows = []
            for q in qs:
                for s in range(n_seeds):
                    r = run_trial(n, m, q, K, noise_rel, kind, seed=10000 + int(noise_rel * 1000) + 100 * q + s)
                    rows.append(r)
                    all_rows.append(r)
            rho_diffs = np.array([r["rho_diff"] for r in rows])
            eta_ratios = np.array([r["eta_ratio"] for r in rows])
            k_sig_diffs = np.array([r["rho_hat"] - r["k_sig"] for r in rows if r["k_sig"] is not None])
            k_adj_bias = np.array([(r["k_sig"] - r["k_true_sig"]) for r in rows if r["k_sig"] is not None and r["k_true_sig"] is not None])
            k_adj_bias_noisyin = np.array([(r["k_sig"] - r["k_true_noisyin"]) for r in rows if r["k_sig"] is not None and r["k_true_noisyin"] is not None])
            w_sig = sum(r["within_1_sig"] for r in rows)
            w_true = sum(r["within_1_true"] for r in rows)
            w_noisyin = sum(r["within_1_noisyin"] for r in rows)
            exact_rho = int(np.sum(rho_diffs == 0))
            w1_rho = int(np.sum(np.abs(rho_diffs) <= 1))
            rec = dict(
                n_trials=len(rows),
                rho_diff_mean=float(rho_diffs.mean()),
                rho_diff_min=int(rho_diffs.min()),
                rho_diff_max=int(rho_diffs.max()),
                rho_exact_frac=exact_rho / len(rows),
                rho_within1_frac=w1_rho / len(rows),
                eta_ratio_median=float(np.median(eta_ratios)),
                within1_ksig=f"{w_sig}/{len(rows)}",
                within1_ktrue_clean=f"{w_true}/{len(rows)}",
                within1_ktrue_noisyin=f"{w_noisyin}/{len(rows)}",
                k_adj_minus_ktrue_clean_mean=float(k_adj_bias.mean()) if len(k_adj_bias) else None,
                k_adj_minus_ktrue_noisyin_mean=float(k_adj_bias_noisyin.mean()) if len(k_adj_bias_noisyin) else None,
                rho_minus_ksig_mean=float(k_sig_diffs.mean()) if len(k_sig_diffs) else None,
            )
            summary[str(noise_rel)][kind] = rec
            print(
                f"{kind:20s} | rho_hat-rho_true: mean={rec['rho_diff_mean']:+5.2f} [{rec['rho_diff_min']:+d},{rec['rho_diff_max']:+d}] "
                f"(within1={w1_rho:2d}/{len(rows)}) | eta_hat/eta_true={rec['eta_ratio_median']:.2f} | "
                f"|rho-k*_adj|<=1: {w_sig:2d}/{len(rows)} | |rho-k*_noisyin|<=1: {w_noisyin:2d}/{len(rows)} | "
                f"mean(k*_adj-k*_noisyin)={rec['k_adj_minus_ktrue_noisyin_mean']:+.2f}"
            )

    out_data = dict(config=dict(n=n, m=m, K=K, qs=list(qs), noise_levels=list(noise_levels), n_seeds=n_seeds), summary=summary, trials=all_rows)
    (OUT / "synthetic_noise.json").write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT / 'synthetic_noise.json'}")


if __name__ == "__main__":
    main()
