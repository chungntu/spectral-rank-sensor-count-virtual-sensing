"""Spectral rank, Kolmogorov-type lower bound beta_k, point-sensor selection, blind FIR check.

S(f): pooled Welch cross-spectral density matrix (F, n, n) from healthy training records.
lam_i(f): eigenvalues of S(f), descending.
noise floor sigma2(f): median of the smallest floor(n/2) eigenvalues per bin (white across channels beyond the signal rank).
signal spectrum S_s(f) = V diag(max(lam - sigma2, 0)) V^H.
rho_eps(f) = #{i : lam_i(f) >= eps * tr S(f)}                       (spectral rank per bin; raw or signal-only)
beta_k     = sum_f sum_{i>k} lam_i(f) / sum_f tr S(f)                (bound for k linear measurements re-chosen per bin; raw or signal-only)
eta_O      = sum_f |O| sigma2(f) / sum_f tr S(f)                     (unpredictable noise share of a lost set O, all in-band bins)
point residual of a fixed sensor set A: sum_f tr(S_OO - S_OA S_AA^-1 S_AO) / sum_f tr S   (all-channel NMSE, measured channels error 0)
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import qr
from scipy.signal import find_peaks
from scipy.signal.windows import hann


# ----------------------------------------------------------------------------- spectra
def welch_csd(Ys, fs, nperseg, band):
    """Pooled one-sided CSD matrix over records.  Returns f (F,), S (F, n, n) complex Hermitian, n_segments."""
    win = hann(nperseg, sym=False); U = float(np.sum(win ** 2)); step = nperseg // 2
    acc = None; count = 0
    for Y in Ys:
        n, T = Y.shape
        nseg = (T - nperseg) // step + 1
        if nseg < 1:
            continue
        idx = np.arange(nperseg)[None, :] + step * np.arange(nseg)[:, None]
        X = np.fft.rfft(np.asarray(Y, dtype=np.float64)[:, idx] * win, axis=-1)      # (n, nseg, F)
        S = np.einsum("isf,jsf->fij", X, X.conj(), optimize=True)
        acc = S if acc is None else acc + S; count += nseg
    S = acc / (count * fs * U)
    S[1:-1] *= 2.0
    f = np.fft.rfftfreq(nperseg, 1.0 / fs)
    sel = (f >= band[0]) & (f <= band[1])
    return f[sel], S[sel], count


def spectral_eigs(S):
    lam = np.linalg.eigvalsh(S)[:, ::-1]
    return np.maximum(lam, 0.0)


def spectral_eigs_vecs(S):
    w, V = np.linalg.eigh(S)
    return np.maximum(w[:, ::-1], 0.0), V[:, :, ::-1]


def noise_floor(lam, m=None):
    """Per-bin white noise level: median of the smallest m eigenvalues (default m = n // 2)."""
    n = lam.shape[1]; m = m or max(1, n // 2)
    return np.median(lam[:, n - m:], axis=1)


def signal_spectrum(lam, V, floor):
    lam_s = np.maximum(lam - floor[:, None], 0.0)
    S_s = np.einsum("fij,fj,fkj->fik", V, lam_s, V.conj(), optimize=True)
    return S_s, lam_s


def energy_mask(lam, frac=0.90):
    """Bins carrying the top `frac` of total in-band energy (sum_f tr S)."""
    tr = lam.sum(axis=1); order = np.argsort(tr)[::-1]
    cum = np.cumsum(tr[order]) / tr.sum()
    k = int(np.searchsorted(cum, frac)) + 1
    mask = np.zeros(len(tr), bool); mask[order[:k]] = True
    return mask


def spectral_rank(lam, eps):
    tr = lam.sum(axis=1, keepdims=True)
    return (lam >= eps * np.maximum(tr, 1e-300)).sum(axis=1)


def beta_curve(lam, mask=None):
    """beta[k], k = 0..n: eigenvalue tail beyond k summed over bins (all bins, or mask), normalised by total energy."""
    L = lam if mask is None else lam[mask]; tot = L.sum()
    tail = np.cumsum(L[:, ::-1], axis=1)[:, ::-1].sum(axis=0)
    return np.concatenate([tail, [0.0]]) / tot


def noise_share(floor, lam, n_lost, mask=None):
    """Unpredictable share: sum_f n_lost * sigma2(f) / sum_f tr S(f) (over all in-band bins unless mask)."""
    fl = floor if mask is None else floor[mask]; tr = lam.sum(axis=1) if mask is None else lam[mask].sum(axis=1)
    return float(n_lost * fl.sum() / tr.sum())


# ----------------------------------------------------------------------------- point sensors
def point_residual(S, A, mask, ridge=1e-8):
    """all-channel and lost-normalised spectral residual for measured set A over bins in mask."""
    n = S.shape[1]; A = np.asarray(A, int); O = np.array([i for i in range(n) if i not in set(A.tolist())])
    Sm = S[mask]
    tot_all = np.trace(Sm, axis1=1, axis2=2).real.sum()
    if len(O) == 0:
        return 0.0, 0.0
    tr_OO = np.einsum("fii->f", Sm[:, O][:, :, O]).real.sum()
    if len(A) == 0:
        return float(tr_OO / tot_all), 1.0
    SAA = Sm[:, A][:, :, A]; SAO = Sm[:, A][:, :, O]
    SAA = SAA + ridge * np.trace(SAA, axis1=1, axis2=2).real[:, None, None] / len(A) * np.eye(len(A))[None] + 1e-30 * np.eye(len(A))[None]
    X = np.linalg.solve(SAA, SAO)
    expl = np.einsum("fao,fao->f", SAO.conj(), X).real.sum()
    res = tr_OO - expl
    return float(max(res, 0.0) / tot_all), float(max(res, 0.0) / max(tr_OO, 1e-300))


def greedy_sensors(S, mask, kmax, names=None, verbose=False):
    n = S.shape[1]; A = []; res = []
    for step in range(kmax):
        best = None
        for j in range(n):
            if j in A:
                continue
            r_all, _ = point_residual(S, A + [j], mask)
            if best is None or r_all < best[0]:
                best = (r_all, j)
        A.append(best[1]); res.append(best[0])
        if verbose:
            print(f"    greedy k={step + 1}: add {names[best[1]] if names else best[1]}  residual={best[0]:.4g}", flush=True)
    return A, res


def qr_pivot_sensors(S, lam, mask, n_bins=10, eps=1e-2):
    """Column-pivoted QR on the leading SPOD vectors of the n_bins most energetic bins (Manohar et al. 2018 style)."""
    tr = lam.sum(axis=1); idx = np.flatnonzero(mask); top = idx[np.argsort(tr[idx])[::-1][:n_bins]]
    cols = []
    for b in top:
        w, V = np.linalg.eigh(S[b]); order = np.argsort(w)[::-1]
        r = max(1, int((w[order] >= eps * max(w.sum(), 1e-300)).sum()))
        for i in order[:r]:
            v = V[:, i] * np.sqrt(max(w[i], 0)); cols.append(v.real); cols.append(v.imag)
    Psi = np.stack(cols, axis=1)
    _, _, piv = qr(Psi.T, pivoting=True, mode="economic")
    return [int(i) for i in piv]


def pod_qr_sensors(C0):
    w, V = np.linalg.eigh(C0); order = np.argsort(w)[::-1]
    Psi = V[:, order] * np.sqrt(np.maximum(w[order], 0))
    _, _, piv = qr(Psi.T, pivoting=True, mode="economic")
    return [int(i) for i in piv]


# ----------------------------------------------------------------------------- mode count (crude FDD)
def fdd_peak_count(f, lam, prominence_db=6.0, min_sep_hz=None):
    """Peaks of the first SPOD eigenvalue (dB) with the given prominence: a crude 'modes in band' count."""
    y = 10 * np.log10(np.maximum(lam[:, 0], 1e-300))
    dist = 1 if min_sep_hz is None else max(1, int(min_sep_hz / (f[1] - f[0])))
    pk, _ = find_peaks(y, prominence=prominence_db, distance=dist)
    return int(len(pk)), f[pk].tolist()


# ----------------------------------------------------------------------------- FIR (lag ordering)
class FirApplier:
    """Apply a FIR W ((2L+1)*m, nO) by FFT; the kernel spectra are cached per record length."""

    def __init__(self, W, L):
        self.L = L; self.nO = W.shape[1]; self.m = W.shape[0] // (2 * L + 1)
        self.h = np.ascontiguousarray(W.reshape(2 * L + 1, self.m, self.nO)[::-1].transpose(1, 2, 0))     # (m, nO, 2L+1): h_shift(q) = w(L - q)
        self._H = {}

    def apply(self, YA):
        from scipy import fft as sfft
        m, T = YA.shape; L = self.L
        if 2 * L + 1 <= 100:                                                                      # short windows: lag-sum of BLAS matmuls is cheaper than FFT
            if not hasattr(self, "_Wt"):
                self._Wt = np.ascontiguousarray(self.h[:, :, ::-1].transpose(2, 1, 0))            # (2L+1, nO, m), index tau_idx = tau + L
            YA64 = np.asarray(YA, dtype=np.float64); out = np.zeros((self.nO, T - 2 * L))
            for i, tau in enumerate(range(-L, L + 1)):
                out += self._Wt[i] @ YA64[:, L + tau: T - L + tau]
            return out.T
        nfft = sfft.next_fast_len(T + 2 * L, real=True)
        if nfft not in self._H:
            self._H[nfft] = sfft.rfft(self.h, nfft, axis=2, workers=-1)                              # (m, nO, F)
        H = self._H[nfft]
        X = sfft.rfft(np.asarray(YA, dtype=np.float64), nfft, axis=1, workers=-1)                     # (m, F)
        P = np.zeros((self.nO, X.shape[1]), dtype=complex)
        for a in range(m):
            P += X[a][None, :] * H[a]
        p = sfft.irfft(P, nfft, axis=1, workers=-1)
        return p[:, 2 * L: T].T                                                                       # (T-2L, nO) == lagged(YA, L) @ W


def fir_apply(W, YA, L):
    return FirApplier(W, L).apply(YA)


def fir_from_cov_fast(C, L, A, O, lam_ridge=1e-3):
    """Vectorised twin of shared.fir_index.fir_from_cov (same normal equations, same ridge); C built for this L (lags -2L..2L)."""
    A = np.asarray(A, int); O = np.asarray(O, int); m = len(A); taus = np.arange(-L, L + 1); d = m * len(taus)
    CAA = C[:, A][:, :, A]                                                   # (4L+1, m, m)
    idx = (taus[None, :] - taus[:, None]) + 2 * L                            # [a, b] -> sig - tau
    XtX = CAA[idx].transpose(0, 2, 1, 3).reshape(d, d)
    XtY = C[(-taus) + 2 * L][:, A][:, :, O].reshape(d, len(O))
    YtY = C[2 * L][np.ix_(O, O)]
    XtX_r = XtX + lam_ridge * np.trace(XtX) / d * np.eye(d)
    W = np.linalg.solve(XtX_r, XtY)
    r_lag = float(np.trace(YtY - XtY.T @ W) / np.trace(YtY))
    return W, max(r_lag, 0.0)


def fir_nmse_for_set(C, L, A, Ys_test, n, fir_from_cov):
    """FIR (window +-L) from healthy lagged covariance C (built for this L) for measured set A; blind NMSE on test records.
    nmse_all: lost-channel error / all-channel energy (per record list + median); nmse_lost; per_channel (median over records);
    r_lag (a priori, lost-normalised), r_lag_all (all-channel normalised)."""
    A = np.asarray(A, int); O = np.array([i for i in range(n) if i not in set(A.tolist())])
    if len(O) == 0:
        return dict(nmse_all=0.0, nmse_lost=0.0, r_lag=0.0, r_lag_all=0.0, per_channel={}, nmse_all_records=[0.0] * len(Ys_test), nmse_lost_records=[0.0] * len(Ys_test))
    W, r_lag = fir_from_cov(C, L, A, O)
    trO = np.trace(C[2 * L][np.ix_(O, O)]); trall = np.trace(C[2 * L])
    e_all, e_lost, per = [], [], []
    applier = FirApplier(W, L)
    for Y in Ys_test:
        Yo = Y[O][:, L: Y.shape[1] - L].T
        P = applier.apply(Y[A])
        err = np.sum((Yo - P) ** 2, axis=0); en_o = np.sum(Yo ** 2, axis=0)
        en_all = np.sum(Y[:, L: Y.shape[1] - L] ** 2)
        e_all.append(float(err.sum() / en_all)); e_lost.append(float(err.sum() / en_o.sum())); per.append(err / np.maximum(en_o, 1e-30))
    per = np.median(np.array(per), axis=0)
    return dict(nmse_all=float(np.median(e_all)), nmse_lost=float(np.median(e_lost)), r_lag=float(r_lag), r_lag_all=float(r_lag * trO / trall),
                per_channel={int(o): float(v) for o, v in zip(O, per)}, nmse_all_records=e_all, nmse_lost_records=e_lost)


def sub_cov(C, L_max, L):
    """Lags -2L..2L out of a covariance stack built for L_max."""
    return C[2 * L_max - 2 * L: 2 * L_max + 2 * L + 1]


# ----------------------------------------------------------------------------- bootstrap
def bootstrap_k_need(E, ks, taus, B=2000, seed=95):
    """E: (n_k, n_rec) per-record NMSE for one method.  Resample records; return per-k median CIs and k_need CIs."""
    rng = np.random.default_rng(seed); n_rec = E.shape[1]
    meds = np.empty((B, len(ks))); kneed = {tau: [] for tau in taus}
    for b in range(B):
        idx = rng.integers(0, n_rec, n_rec)
        m = np.median(E[:, idx], axis=1); meds[b] = m
        for tau in taus:
            hit = [k for k, v in zip(ks, m) if v <= tau]
            kneed[tau].append(min(hit) if hit else np.inf)
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.median(v)), float(np.percentile(v, 97.5))]
    out = dict(median_nmse_ci={int(k): ci(meds[:, i]) for i, k in enumerate(ks)})
    for tau in taus:
        arr = np.array(kneed[tau], dtype=float)
        out[f"k_need_ci_tau={tau}"] = [None if not np.isfinite(x) else int(x) for x in (np.percentile(arr, 2.5), np.median(arr), np.percentile(arr, 97.5))]
        out[f"p_not_reached_tau={tau}"] = float(np.mean(~np.isfinite(arr)))
    return out
