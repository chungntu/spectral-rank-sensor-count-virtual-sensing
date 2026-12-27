"""Real-data technical checks.

Tasks (run all by default, or specify task names):
  subspace      : Subspace capture & numerical conditioning of fixed layout at k = rho_max
  hbta          : HBTA separate P1/P2, shorter Welch windows, & coordinates of hardest channels
  route345      : Route 345 per-passage noise floor & spectral rank agreement
  berg_tb       : Bergsoysund time-blocked full k=1..13 curves & train-vs-test noise/sea-state
  causal        : Causal FIR (lags -L..0 and -2L..0) vs two-sided FIR across all 8 cases (unit steps around k*)
  train_boot    : Train-side record bootstrap of spectral rank rho_max (LUMO 40 recs, Bergsoysund 100 recs)
  fine_and_L    : Finer unit-step k grid + per-k LOO FIR half-window tuning across all 8 cases

All outputs are written ONLY inside results/robustness/.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
RESULTS = ROOT / "results"
OUT = ROOT / "results" / "robustness"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(CODE / "shared"))

import loaders  # noqa: E402
import run_analysis  # noqa: E402
from fir_index import lagged_cov  # noqa: E402
from spectral_fir import (  # noqa: E402
    energy_mask,
    fir_from_cov_fast,
    fir_nmse_for_set,
    greedy_sensors,
    noise_floor,
    noise_share,
    point_residual,
    signal_spectrum,
    spectral_eigs_vecs,
    spectral_rank,
    sub_cov,
    welch_csd,
)
from recoverability_core import bandpass  # noqa: E402

EPS = 1e-2
TAU = 0.05


def log(msg: str):
    print(msg, flush=True)


# ----------------------------------------------------------------------------- Causal FIR
def fir_from_cov_causal(C: np.ndarray, L_cov: int, M: int, A, O, lam_ridge: float = 1e-3):
    """Strictly causal FIR filter y_O(t) = sum_{tau=-M}^{0} W_tau y_A(t + tau).
    C is built for L_cov (lags -2*L_cov .. +2*L_cov), valid for any M <= 2*L_cov.
    """
    A = np.asarray(A, int)
    O = np.asarray(O, int)
    m = len(A)
    taus = np.arange(-M, 1)  # -M, ..., 0 (past and present only)
    d = m * len(taus)
    CAA = C[:, A][:, :, A]
    idx = (taus[None, :] - taus[:, None]) + 2 * L_cov
    XtX = CAA[idx].transpose(0, 2, 1, 3).reshape(d, d)
    XtY = C[(-taus) + 2 * L_cov][:, A][:, :, O].reshape(d, len(O))
    YtY = C[2 * L_cov][np.ix_(O, O)]
    XtX_r = XtX + lam_ridge * np.trace(XtX) / d * np.eye(d)
    W = np.linalg.solve(XtX_r, XtY)
    r_lag = float(np.trace(YtY - XtY.T @ W) / np.trace(YtY))
    return W, max(r_lag, 0.0)


def apply_causal_fir(W: np.ndarray, YA: np.ndarray, M: int, t_start: int, t_end: int) -> np.ndarray:
    """Apply causal FIR W ((M+1)*m, nO) with lags tau=-M..0 to YA (m, T) for t in [t_start, t_end)."""
    from scipy import fft as sfft

    m, T = YA.shape
    nO = W.shape[1]
    n_lags = M + 1
    assert t_start >= M and t_end <= T
    if n_lags <= 100:
        Wt = np.ascontiguousarray(W.reshape(n_lags, m, nO).transpose(0, 2, 1))  # (n_lags, nO, m), idx i -> tau = i - M
        YA64 = np.asarray(YA, dtype=np.float64)
        out = np.zeros((nO, t_end - t_start), dtype=np.float64)
        for i, tau in enumerate(range(-M, 1)):
            out += Wt[i] @ YA64[:, t_start + tau : t_end + tau]
        return out.T
    # FFT convolution: p[t] = sum_{q=0}^{M} h[q] * YA[t - q], where h[q] = W_{tau=-q}
    h = np.ascontiguousarray(W.reshape(n_lags, m, nO)[::-1].transpose(1, 2, 0))  # (m, nO, M+1), q=0 -> tau=0, q=M -> tau=-M
    nfft = sfft.next_fast_len(T + M, real=True)
    H = sfft.rfft(h, nfft, axis=2, workers=-1)
    X = sfft.rfft(np.asarray(YA, dtype=np.float64), nfft, axis=1, workers=-1)
    P = np.zeros((nO, X.shape[1]), dtype=complex)
    for a in range(m):
        P += X[a][None, :] * H[a]
    p = sfft.irfft(P, nfft, axis=1, workers=-1)
    return p[:, t_start:t_end].T


def causal_fir_nmse(C_full: np.ndarray, L_max: int, M: int, A, Ys_test, n: int, eval_margin: int | None = None):
    """Evaluate strictly causal FIR (lags -M..0) on Ys_test.
    If eval_margin is given (e.g. max(L, M)), evaluate on [eval_margin, T - eval_margin] for fair comparison.
    """
    A = np.asarray(A, int)
    O = np.array([i for i in range(n) if i not in set(A.tolist())])
    if len(O) == 0:
        return dict(nmse_all=0.0, nmse_lost=0.0, nmse_all_records=[0.0] * len(Ys_test))
    W, r_lag = fir_from_cov_causal(C_full, L_max, M, A, O)
    e_all, e_lost = [], []
    for Y in Ys_test:
        T = Y.shape[1]
        t0 = max(M, eval_margin or M)
        t1 = T - (eval_margin or 0)
        Yo = Y[O][:, t0:t1].T
        P = apply_causal_fir(W, Y[A], M, t0, t1)
        err = np.sum((Yo - P) ** 2, axis=0)
        en_o = np.sum(Yo ** 2, axis=0)
        en_all = np.sum(Y[:, t0:t1] ** 2)
        e_all.append(float(err.sum() / en_all))
        e_lost.append(float(err.sum() / en_o.sum()))
    return dict(nmse_all=float(np.median(e_all)), nmse_lost=float(np.median(e_lost)), nmse_all_records=e_all, nmse_lost_records=e_lost)


def _verify_causal_applier():
    rng = np.random.default_rng(42)
    m, nO, T = 3, 4, 600
    for M in (12, 120):
        W = rng.standard_normal(((M + 1) * m, nO))
        YA = rng.standard_normal((m, T))
        t0, t1 = M + 10, T - 10
        got = apply_causal_fir(W, YA, M, t0, t1)
        # Direct reference
        Wt = W.reshape(M + 1, m, nO)
        ref = np.zeros((t1 - t0, nO))
        for i, tau in enumerate(range(-M, 1)):
            ref += YA[:, t0 + tau : t1 + tau].T @ Wt[i]
        assert np.allclose(got, ref, atol=1e-10), f"Mismatch for M={M}: {np.max(np.abs(got - ref))}"
    log("[ok] Causal FIR applier verified (short & FFT paths match exact definition to 1e-10).")


# ----------------------------------------------------------------------------- Data loaders (exact paper splits)
def get_route345_cases():
    cfg = run_analysis.CFG["route345"]
    xy, names, recs = loaders.load_route345()
    out = {}
    for ax in ("y", "z"):
        tr = [r["Y"][ax] for r in recs if r["state"] == "baseline_1"]
        te = [r["Y"][ax] for r in recs if r["state"] == "baseline_2"]
        tr_names = [f"{r['state']}/{r['test']}" for r in recs if r["state"] == "baseline_1"]
        te_names = [f"{r['state']}/{r['test']}" for r in recs if r["state"] == "baseline_2"]
        out[f"route345_{ax}_foldA"] = dict(names=names, xy=xy, train=tr, test=te, tr_names=tr_names, te_names=te_names, cfg=cfg)
    return out


def get_hbta_case():
    cfg = run_analysis.CFG["hbta"]
    xyz, names, recs = loaders.load_hbta("z")
    uds = [r for r in recs if r["state"] == "UDS"]
    tr = [r for r in uds if r["name"].endswith("_01")]
    te = [r for r in uds if r["name"].endswith("_02")]
    return dict(
        names=names,
        xyz=xyz,
        uds_recs=uds,
        train=[r["Y"] for r in tr],
        test=[r["Y"] for r in te],
        tr_meta=tr,
        te_meta=te,
        cfg=cfg,
    )


def get_lumo_cases():
    cfg = run_analysis.CFG["lumo"]
    meta = loaders.lumo_meta()
    keep, _, _ = loaders.lumo_screen(meta)
    rng = np.random.default_rng(24)
    healthy = [m for m in keep if m["state"] == "healthy"]
    train_m = list(rng.choice([m for m in healthy if m["month"] in ("2020-08", "2020-09")], 40, replace=False))
    tn = {m["name"] for m in train_m}
    test_m = []
    for month in sorted({m["month"] for m in healthy}):
        if month in ("2020-08", "2020-09"):
            continue
        cand = [m for m in healthy if m["month"] == month and m["name"] not in tn]
        test_m += list(rng.choice(cand, min(5, len(cand)), replace=False))
    tr_b = [loaders.load_lumo_block(m["file"]) for m in train_m]
    te_b = [loaders.load_lumo_block(m["file"]) for m in test_m]
    names = [f"ML{i + 1}(z={z:.2f})" for i, z in enumerate(loaders.LUMO_Z)]
    return {
        f"lumo_{ax}": dict(names=names, train=[b[ax] for b in tr_b], test=[b[ax] for b in te_b], cfg=cfg)
        for ax in ("x", "y")
    }


def get_berg_cases():
    cfg = run_analysis.CFG["bergsoysund"]
    xyz, sensors, recs = loaders.load_bergsoysund(n_train=100, n_test=50, seed=0, band=cfg["band"], decim=1, verbose=False)
    tr = [r for r in recs if r["split"] == "train"]
    te = [r for r in recs if r["split"] == "test"]
    return {
        f"bergsoysund_{ax}": dict(names=sensors, xyz=xyz, train=[r["Y"][ax] for r in tr], test=[r["Y"][ax] for r in te], cfg=cfg)
        for ax in ("x", "y", "z")
    }


# ----------------------------------------------------------------------------- TASK 1: Subspace capture & conditioning
def task_subspace(berg, r345, hbta):
    log("\n=== TASK: SUBSPACE CAPTURE & NUMERICAL CONDITIONING AT k = rho_max ===")
    cases = {
        "bergsoysund_x": berg["bergsoysund_x"],
        "bergsoysund_y": berg["bergsoysund_y"],
        "bergsoysund_z": berg["bergsoysund_z"],
        "route345_y_foldA": r345["route345_y_foldA"],
        "hbta_z_allUDS": hbta,
    }
    res = {}
    for cname, data in cases.items():
        cfg = data["cfg"]
        f, S, _ = welch_csd(data["train"], cfg["fs"], cfg["nperseg"], cfg["band"])
        lam, V = spectral_eigs_vecs(S)
        floor = noise_floor(lam)
        S_s, lam_s = signal_spectrum(lam, V, floor)
        mask = energy_mask(lam_s, 0.90)
        rho_f = spectral_rank(lam_s, EPS)
        rho_max = int(rho_f[mask].max())
        n = S.shape[1]
        greedy_order, _ = greedy_sensors(S_s, mask, rho_max)

        def eval_layout(A):
            A = np.asarray(A, int)
            O = np.array([i for i in range(n) if i not in set(A.tolist())])
            idx_m = np.flatnonzero(mask)
            smin_list, amp_list, cap_list, cond_saa_list, freq_list, r_list, en_list = [], [], [], [], [], [], []
            tot_e = lam_s[mask].sum(axis=1)
            for b in idx_m:
                r = int(rho_f[b])
                if r < 1:
                    continue
                Ur = V[b, :, :r]             # (n, r)
                UrA = Ur[A, :]               # (k, r)
                sv = np.linalg.svd(UrA, compute_uv=False)
                smin = float(sv[-1])
                amp = float(1.0 / max(smin, 1e-12))
                # Per-bin Wiener capture on signal spectrum
                tr_b = float(np.trace(S_s[b]).real)
                if len(O) > 0 and tr_b > 0:
                    SAA = S_s[b][np.ix_(A, A)]
                    SAO = S_s[b][np.ix_(A, O)]
                    tr_AA = float(np.trace(SAA).real)
                    # Condition number of SAA restricted to its top-r eigenvalues (since SAA has rank <= r(f))
                    ev_aa = np.linalg.eigvalsh(SAA)[::-1]
                    cond_r = float(ev_aa[0] / max(ev_aa[min(r, len(A)) - 1], 1e-30))
                    SAA_reg = SAA + 1e-8 * (tr_AA / len(A)) * np.eye(len(A)) + 1e-30 * np.eye(len(A))
                    X = np.linalg.solve(SAA_reg, SAO)
                    expl = float(np.sum(SAO.conj() * X).real)
                    tr_OO = float(np.trace(S_s[b][np.ix_(O, O)]).real)
                    cap = 1.0 - max(tr_OO - expl, 0.0) / tr_b
                else:
                    cap, cond_r = 1.0, 1.0
                smin_list.append(smin)
                amp_list.append(amp)
                cap_list.append(cap)
                cond_saa_list.append(cond_r)
                freq_list.append(float(f[b]))
                r_list.append(r)
                en_list.append(float(tr_b))
            smin_arr = np.array(smin_list)
            amp_arr = np.array(amp_list)
            cap_arr = np.array(cap_list)
            en_arr = np.array(en_list)
            return dict(
                n_bins=len(smin_arr),
                smin_min=float(smin_arr.min()),
                smin_p10=float(np.percentile(smin_arr, 10)),
                smin_med=float(np.median(smin_arr)),
                amp_med=float(np.median(amp_arr)),
                amp_p90=float(np.percentile(amp_arr, 90)),
                amp_max=float(amp_arr.max()),
                cap_min=float(cap_arr.min()),
                cap_p10=float(np.percentile(cap_arr, 10)),
                cap_med=float(np.median(cap_arr)),
                cap_energy_weighted=float(np.sum(cap_arr * en_arr) / np.sum(en_arr)),
                cond_r_med=float(np.median(cond_saa_list)),
                cond_r_p90=float(np.percentile(cond_saa_list, 90)),
                per_bin=dict(f=freq_list, r=r_list, energy=en_list, smin=smin_list, amp=amp_list, capture=cap_list),
            )

        g_stats = eval_layout(greedy_order)
        # Compare with 20 random layouts of the same size k = rho_max
        rng = np.random.default_rng(123)
        rnd_amps, rnd_caps, rnd_smins = [], [], []
        for _ in range(20):
            A_rnd = rng.choice(n, rho_max, replace=False)
            rs = eval_layout(A_rnd)
            rnd_amps.append(rs["amp_p90"])
            rnd_caps.append(rs["cap_energy_weighted"])
            rnd_smins.append(rs["smin_p10"])

        # For Bergsoysund y, break down by the 3 main wave bands (0.29-0.64 Hz, 61 bins) plus isolated higher-f bins (4 bins at 0.85-1.08 Hz)
        band_summary = []
        if cname == "bergsoysund_y":
            pb = g_stats["per_bin"]
            f_arr = np.array(pb["f"])
            for bname, flo, fhi in [
                ("Band 1 (0.29-0.41 Hz)", 0.285, 0.41),
                ("Band 2 (0.41-0.52 Hz)", 0.41, 0.52),
                ("Band 3 (0.52-0.64 Hz)", 0.52, 0.64),
                ("Isolated bins (0.85-1.08 Hz)", 0.80, 1.15),
            ]:
                sel = (f_arr >= flo) & (f_arr < fhi)
                if sel.any():
                    band_summary.append(dict(
                        band=bname,
                        n_bins=int(sel.sum()),
                        max_rank=int(np.max(np.array(pb["r"])[sel])),
                        smin_med=float(np.median(np.array(pb["smin"])[sel])),
                        smin_min=float(np.min(np.array(pb["smin"])[sel])),
                        smin_max=float(np.max(np.array(pb["smin"])[sel])),
                        amp_med=float(np.median(np.array(pb["amp"])[sel])),
                        cap_med=float(np.median(np.array(pb["capture"])[sel])),
                        cap_min=float(np.min(np.array(pb["capture"])[sel])),
                    ))

        res[cname] = dict(
            n=n,
            rho_max=rho_max,
            sensors=[data["names"][i] for i in greedy_order],
            greedy={k: v for k, v in g_stats.items() if k != "per_bin"},
            per_bin=g_stats["per_bin"] if cname.startswith("bergsoysund") else None,
            random_20_median=dict(smin_p10=float(np.median(rnd_smins)), amp_p90=float(np.median(rnd_amps)), cap_energy_weighted=float(np.median(rnd_caps))),
            band_summary=band_summary,
        )
        log(
            f"  {cname:18s} (k=rho={rho_max:2d}/{n:2d}): greedy smin(min/p10/med)={g_stats['smin_min']:.3f}/{g_stats['smin_p10']:.3f}/{g_stats['smin_med']:.3f} | "
            f"amp(med/p90/max)={g_stats['amp_med']:.2f}/{g_stats['amp_p90']:.2f}/{g_stats['amp_max']:.2f} | "
            f"capture(min/med/E-w)={100*g_stats['cap_min']:.1f}/{100*g_stats['cap_med']:.1f}/{100*g_stats['cap_energy_weighted']:.1f}% | "
            f"vs random(med of 20): smin_p10={np.median(rnd_smins):.3f}, amp_p90={np.median(rnd_amps):.2f}, cap_Ew={100*np.median(rnd_caps):.1f}%"
        )
        for bs in band_summary:
            log(f"     {bs['band']}: bins={bs['n_bins']}, max_r={bs['max_rank']}, smin(med/min)={bs['smin_med']:.3f}/{bs['smin_min']:.3f}, amp_med={bs['amp_med']:.2f}, capture(med/min)={100*bs['cap_med']:.1f}/{100*bs['cap_min']:.1f}%")

    (OUT / "subspace_conditioning.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# ----------------------------------------------------------------------------- TASK 2: HBTA P1 vs P2 & shorter Welch windows + coords
def task_hbta(hbta):
    log("\n=== TASK: HBTA SEPARATE P1/P2, SHORTER WELCH WINDOWS & CHANNEL COORDS ===")
    cfg = hbta["cfg"]
    uds = hbta["uds_recs"]
    names = hbta["names"]
    xyz = hbta["xyz"]

    subsets = {
        "P1_only (2 sweeps)": [r["Y"] for r in uds if r["shaker"] == "P1" and r["name"].endswith("_01")],
        "P2_only_all (2 sweeps + 1 noise)": [r["Y"] for r in uds if r["shaker"] == "P2" and r["name"].endswith("_01")],
        "P2_sweeps_only (2 sweeps)": [r["Y"] for r in uds if r["shaker"] == "P2" and r["name"].endswith("_01") and r["mode"] == "SM"],
        "P1+P2_pooled (5 records, paper)": [r["Y"] for r in uds if r["name"].endswith("_01")],
        "P1+P2_sweeps_only (4 sweeps)": [r["Y"] for r in uds if r["name"].endswith("_01") and r["mode"] == "SM"],
    }
    nperseg_list = [1024, 512, 256, 128]  # 10.24 s, 5.12 s, 2.56 s, 1.28 s
    res = {"welch_and_shaker": {}, "channel_coords_k5": []}

    for sname, Ys in subsets.items():
        res["welch_and_shaker"][sname] = {}
        line = f"  {sname:34s}:"
        for nps in nperseg_list:
            f, S, K = welch_csd(Ys, cfg["fs"], nps, cfg["band"])
            lam, V = spectral_eigs_vecs(S)
            floor = noise_floor(lam)
            _, lam_s = signal_spectrum(lam, V, floor)
            mask = energy_mask(lam_s, 0.90)
            rho_max = int(spectral_rank(lam_s, EPS)[mask].max())
            rho_med = float(np.median(spectral_rank(lam_s, EPS)[mask]))
            eta = noise_share(floor, lam, S.shape[1])
            res["welch_and_shaker"][sname][str(nps)] = dict(
                win_s=nps / cfg["fs"], df_hz=cfg["fs"] / nps, K=int(K), rho_max=rho_max, rho_med=rho_med, eta_n=eta
            )
            line += f"  nperseg={nps}({nps/cfg['fs']:.2f}s,K={K}):rho={rho_max}"
        log(line)

    # Also test P2_only reconstruction on P2_rep2 and on P1_rep2 (for completeness with P1_only)
    p2_tr = [r["Y"] for r in uds if r["shaker"] == "P2" and r["name"].endswith("_01")]
    p2_te_same = [r["Y"] for r in uds if r["shaker"] == "P2" and r["name"].endswith("_02")]
    p2_te_other = [r["Y"] for r in uds if r["shaker"] == "P1" and r["name"].endswith("_02")]
    f, S, _ = welch_csd(p2_tr, cfg["fs"], cfg["nperseg"], cfg["band"])
    lam, V = spectral_eigs_vecs(S)
    floor = noise_floor(lam)
    S_s, lam_s = signal_spectrum(lam, V, floor)
    mask = energy_mask(lam_s, 0.90)
    rho_p2 = int(spectral_rank(lam_s, EPS)[mask].max())
    eta_p2 = noise_share(floor, lam, len(names))
    greedy_p2, _ = greedy_sensors(S_s, mask, 12)
    L_use = 8
    C_p2 = lagged_cov(p2_tr, L_use)
    p2_eval = {}
    for k in [1, 2, 3, 4, 5, 6, 8, 10, 12]:
        A = greedy_p2[:k]
        eta_O = noise_share(floor, lam, len(names) - k)
        r_same = fir_nmse_for_set(C_p2, L_use, A, p2_te_same, len(names), fir_from_cov_fast)
        r_other = fir_nmse_for_set(C_p2, L_use, A, p2_te_other, len(names), fir_from_cov_fast)
        sig_same = float(np.median([max(v - eta_O, 0.0) / (1.0 - eta_p2) for v in r_same["nmse_all_records"]]))
        sig_other = float(np.median([max(v - eta_O, 0.0) / (1.0 - eta_p2) for v in r_other["nmse_all_records"]]))
        p2_eval[str(k)] = dict(same_P2_sig=sig_same, same_P2_raw=r_same["nmse_all"], other_P1_sig=sig_other, other_P1_raw=r_other["nmse_all"])
    res["P2_only_recon"] = dict(rho_max=rho_p2, eval=p2_eval)
    log(f"  P2_only recon (L=8, rho={rho_p2}): k=4 same={100*p2_eval['4']['same_P2_sig']:.2f}% other_P1={100*p2_eval['4']['other_P1_sig']:.2f}% | k=5 same={100*p2_eval['5']['same_P2_sig']:.2f}% other_P1={100*p2_eval['5']['other_P1_sig']:.2f}% | k=6 same={100*p2_eval['6']['same_P2_sig']:.2f}% | k=12 other_P1={100*p2_eval['12']['other_P1_sig']:.2f}%")

    # Coordinates of retained 5 and top 12 hardest omitted channels from Part 1
    p1_data = json.loads((OUT / "saved_metrics.json").read_text(encoding="utf-8"))
    name_to_xyz = {nm: [float(c) for c in xyz[i]] for i, nm in enumerate(names)}
    retained_5 = ["AL34", "AG04", "AL07", "AL31", "AG15"]
    log(f"  HBTA span x-range: [{xyz[:,0].min():.2f}, {xyz[:,0].max():.2f}] m, y-range: [{xyz[:,1].min():.2f}, {xyz[:,1].max():.2f}] m")
    log("  Retained 5 sensors coordinates:")
    for nm in retained_5:
        log(f"    {nm:6s}: xyz = {np.round(name_to_xyz[nm], 2).tolist()}")
    log("  Top 12 hardest omitted channels at k=5 with coordinates:")
    for item in p1_data["hbta_k5_channels"][:12]:
        c = name_to_xyz[item["name"]]
        entry = dict(**item, xyz=c)
        res["channel_coords_k5"].append(entry)
        log(f"    #{item['rank']:2d} {item['name']:6s}: NMSE={100*item['nmse']:5.2f}%, xyz={np.round(c, 2).tolist()}")

    res["retained_5_xyz"] = {nm: name_to_xyz[nm] for nm in retained_5}
    res["span_bounds"] = dict(x=[float(xyz[:, 0].min()), float(xyz[:, 0].max())], y=[float(xyz[:, 1].min()), float(xyz[:, 1].max())], z=[float(xyz[:, 2].min()), float(xyz[:, 2].max())])
    (OUT / "hbta_check.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# ----------------------------------------------------------------------------- TASK 3: Route 345 individual truck passages
def task_route345(r345):
    log("\n=== TASK: ROUTE 345 INDIVIDUAL PASSAGES — NOISE FLOOR & RANK AGREEMENT ===")
    res = {}
    for ax in ("y", "z"):
        data = r345[f"route345_{ax}_foldA"]
        cfg = data["cfg"]
        f, S_pool, K_pool = welch_csd(data["train"], cfg["fs"], cfg["nperseg"], cfg["band"])
        lam_p, V_p = spectral_eigs_vecs(S_pool)
        fl_pool = noise_floor(lam_p)
        _, lam_sp = signal_spectrum(lam_p, V_p, fl_pool)
        mask_p = energy_mask(lam_sp, 0.90)
        rho_p = spectral_rank(lam_sp, EPS)
        rho_max_p = int(rho_p[mask_p].max())
        peak_bins = np.flatnonzero(mask_p & (rho_p == rho_max_p))

        # Per-passage analysis on 3 training records (baseline 1) and 3 test records (baseline 2)
        tr_floors, tr_infos = [], []
        for Y, nm in zip(data["train"], data["tr_names"]):
            _, Si, Ki = welch_csd([Y], cfg["fs"], cfg["nperseg"], cfg["band"])
            lami, Vi = spectral_eigs_vecs(Si)
            fli = noise_floor(lami)
            _, lam_si = signal_spectrum(lami, Vi, fli)
            mi = energy_mask(lam_si, 0.90)
            ri_raw = spectral_rank(lami, EPS)
            ri_sig = spectral_rank(lam_si, EPS)
            tr_floors.append(fli)
            tr_infos.append(dict(
                name=nm, K=int(Ki), eta_n=noise_share(fli, lami, Si.shape[1]),
                rho_raw_max=int(ri_raw[energy_mask(lami, 0.90)].max()),
                rho_sig_max=int(ri_sig[mi].max()),
                rho_at_pooled_peak_bins=[int(ri_sig[b]) for b in peak_bins],
            ))
        te_infos = []
        for Y, nm in zip(data["test"], data["te_names"]):
            _, Si, Ki = welch_csd([Y], cfg["fs"], cfg["nperseg"], cfg["band"])
            lami, Vi = spectral_eigs_vecs(Si)
            fli = noise_floor(lami)
            _, lam_si = signal_spectrum(lami, Vi, fli)
            mi = energy_mask(lam_si, 0.90)
            ri_sig = spectral_rank(lam_si, EPS)
            te_infos.append(dict(name=nm, K=int(Ki), eta_n=noise_share(fli, lami, Si.shape[1]), rho_sig_max=int(ri_sig[mi].max())))

        F_arr = np.array(tr_floors)  # (3, F)
        ratios_all = F_arr.max(axis=0) / np.maximum(F_arr.min(axis=0), 1e-30)
        cv_all = F_arr.std(axis=0, ddof=1) / np.maximum(F_arr.mean(axis=0), 1e-30)
        rel_to_pool = F_arr / np.maximum(fl_pool[None, :], 1e-30)

        peak_details = []
        for b in peak_bins:
            vals = F_arr[:, b]
            peak_details.append(dict(
                freq_hz=float(f[b]),
                pooled_floor=float(fl_pool[b]),
                per_record_floors=[float(v) for v in vals],
                max_over_min_ratio=float(vals.max() / vals.min()),
                spread_db=float(10 * np.log10(vals.max() / vals.min())),
                cv=float(vals.std(ddof=1) / vals.mean()),
                rel_to_pooled=[float(v / fl_pool[b]) for v in vals],
            ))

        res[ax] = dict(
            pooled_rho_max=rho_max_p,
            pooled_K=int(K_pool),
            pooled_eta_n=noise_share(fl_pool, lam_p, S_pool.shape[1]),
            peak_freqs_hz=[float(f[b]) for b in peak_bins],
            peak_floor_details=peak_details,
            peak_max_over_min_median=float(np.median([p["max_over_min_ratio"] for p in peak_details])),
            peak_max_over_min_max=float(np.max([p["max_over_min_ratio"] for p in peak_details])),
            peak_spread_db_median=float(np.median([p["spread_db"] for p in peak_details])),
            peak_spread_db_max=float(np.max([p["spread_db"] for p in peak_details])),
            peak_cv_median=float(np.median([p["cv"] for p in peak_details])),
            energetic_bins_ratio_median=float(np.median(ratios_all[mask_p])),
            energetic_bins_cv_median=float(np.median(cv_all[mask_p])),
            train_passages=tr_infos,
            test_passages=te_infos,
        )
        log(f"  Route 345 {ax}: pooled rho_max={rho_max_p} at freqs {np.round(res[ax]['peak_freqs_hz'], 2).tolist()} Hz (n={len(peak_bins)} bins)")
        log(f"     Floor agreement at peak bins: max/min ratio med={res[ax]['peak_max_over_min_median']:.2f}x (max={res[ax]['peak_max_over_min_max']:.2f}x), spread={res[ax]['peak_spread_db_median']:.2f} dB (max {res[ax]['peak_spread_db_max']:.2f} dB), CV med={100*res[ax]['peak_cv_median']:.1f}%")
        log(f"     Floor agreement over all energetic bins: max/min ratio med={res[ax]['energetic_bins_ratio_median']:.2f}x, CV med={100*res[ax]['energetic_bins_cv_median']:.1f}%")
        for p in tr_infos:
            log(f"     Train {p['name']}: K={p['K']}, eta={100*p['eta_n']:.2f}%, rho_sig={p['rho_sig_max']} (raw={p['rho_raw_max']})")
        for p in te_infos:
            log(f"     Test  {p['name']}: K={p['K']}, eta={100*p['eta_n']:.2f}%, rho_sig={p['rho_sig_max']}")

    (OUT / "route345_passages.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# ----------------------------------------------------------------------------- TASK 4: Bergsoysund time-blocked full k=1..13 + diagnostics
def task_berg_tb():
    log("\n=== TASK: BERGSOYSUND TIME-BLOCKED FULL GRID k=1..13 & DIAGNOSTICS ===")
    cfg = run_analysis.CFG["bergsoysund"]
    inv = loaders.berg_inventory()
    names = np.array(inv["names"])
    n_ok = np.array(inv["n_ok"])
    cand = np.flatnonzero(n_ok == 42)
    cand = cand[np.argsort(names[cand])]

    recs, sensors = [], None
    with h5py.File(loaders.BERG_H5, "r") as f:
        gs = f[".global_stats"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            U = np.nanmean(np.array([gs["mean"]["wind"][a]["U"][:] for a in sorted(gs["mean"]["wind"].keys())]), axis=0)
            Hs = np.nanmean(np.array([gs["std"]["wave"][w]["h"][:] for w in sorted(gs["std"]["wave"].keys())]), axis=0)

        def ok(i):
            return f[names[i]]["acceleration"]["4N"]["z"].shape[0] >= 18000

        early = []
        for i in cand:
            if ok(i):
                early.append(i)
            if len(early) >= 100:
                break
        late = []
        for i in cand[::-1]:
            if ok(i) and i not in early:
                late.append(i)
            if len(late) >= 50:
                break
        late = late[::-1]
        log(f"  Early train: {names[early[0]]} .. {names[early[-1]]} | wind U med={np.nanmedian(U[early]):.2f} m/s, wave proxy med={np.nanmedian(Hs[early]):.3f} m")
        log(f"  Late  test : {names[late[0]]} .. {names[late[-1]]} | wind U med={np.nanmedian(U[late]):.2f} m/s, wave proxy med={np.nanmedian(Hs[late]):.3f} m")

        for split, idx in (("train", early), ("test", late)):
            for i in idx:
                g = f[names[i]]["acceleration"]
                if sensors is None:
                    sensors = sorted(g.keys())
                Y = np.array([[g[s][ax][:] for ax in ("x", "y", "z")] for s in sensors], dtype=float) * loaders.G
                T = Y.shape[2]
                Y = Y - Y.mean(axis=2, keepdims=True)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    Y = bandpass(Y.reshape(-1, T), 10.0, cfg["band"][0], cfg["band"][1]).reshape(len(sensors), 3, T)
                recs.append(dict(name=names[i], split=split, wind_U=float(U[i]), wave_h=float(Hs[i]), Y={ax: Y[:, k, :].astype(np.float32) for k, ax in enumerate(("x", "y", "z"))}))

    tr = [r for r in recs if r["split"] == "train"]
    te = [r for r in recs if r["split"] == "test"]
    out = dict(
        train_period=[str(names[early[0]]), str(names[early[-1]])],
        test_period=[str(names[late[0]]), str(names[late[-1]])],
        wind_U_median=dict(train=float(np.nanmedian([r["wind_U"] for r in tr])), test=float(np.nanmedian([r["wind_U"] for r in te]))),
        wave_h_median=dict(train=float(np.nanmedian([r["wave_h"] for r in tr])), test=float(np.nanmedian([r["wave_h"] for r in te]))),
        axes={},
    )

    for ax in ("x", "y", "z"):
        Ytr = [r["Y"][ax] for r in tr]
        Yte = [r["Y"][ax] for r in te]
        n = len(sensors)
        # Load saved L_sat from existing timeblock JSON to guarantee identical L
        tb_saved = json.loads((RESULTS / "reconstruction" / f"bergsoysund_{ax}_timeblock.json").read_text(encoding="utf-8"))
        L_use = int(tb_saved["L_sat"])

        # Train spectrum
        f_tr, S_tr, _ = welch_csd(Ytr, cfg["fs"], cfg["nperseg"], cfg["band"])
        lam_tr, V_tr = spectral_eigs_vecs(S_tr)
        fl_tr = noise_floor(lam_tr)
        S_s_tr, lam_s_tr = signal_spectrum(lam_tr, V_tr, fl_tr)
        mask_tr = energy_mask(lam_s_tr, 0.90)
        rho_tr = int(spectral_rank(lam_s_tr, EPS)[mask_tr].max())
        eta_tr = noise_share(fl_tr, lam_tr, n)

        # Test spectrum (for diagnostic understanding ONLY — never used in fitting!)
        _, S_te, _ = welch_csd(Yte, cfg["fs"], cfg["nperseg"], cfg["band"])
        lam_te, V_te = spectral_eigs_vecs(S_te)
        fl_te = noise_floor(lam_te)
        _, lam_s_te = signal_spectrum(lam_te, V_te, fl_te)
        mask_te = energy_mask(lam_s_te, 0.90)
        rho_te = int(spectral_rank(lam_s_te, EPS)[mask_te].max())
        eta_te = noise_share(fl_te, lam_te, n)

        rms_tr = float(np.median([np.sqrt(np.mean(Y ** 2)) for Y in Ytr]))
        rms_te = float(np.median([np.sqrt(np.mean(Y ** 2)) for Y in Yte]))
        tot_tr = float(np.trace(S_tr, axis1=1, axis2=2).real.sum())
        tot_te = float(np.trace(S_te, axis1=1, axis2=2).real.sum())
        fl_sum_tr = float(fl_tr.sum())
        fl_sum_te = float(fl_te.sum())

        # Greedy full grid k=1..13
        greedy_order, _ = greedy_sensors(S_s_tr, mask_tr, n - 1)
        C = lagged_cov(Ytr, L_use)
        curve = []
        for k in range(1, n):
            A = greedy_order[:k]
            eta_O_tr = noise_share(fl_tr, lam_tr, n - k)
            eta_O_te = noise_share(fl_te, lam_te, n - k)
            res = fir_nmse_for_set(C, L_use, A, Yte, n, fir_from_cov_fast)
            sig_tr_adj = float(np.median([max(v - eta_O_tr, 0.0) / (1.0 - eta_tr) for v in res["nmse_all_records"]]))
            sig_te_adj = float(np.median([max(v - eta_O_te, 0.0) / (1.0 - eta_te) for v in res["nmse_all_records"]]))
            curve.append(dict(
                k=k, nmse_all=res["nmse_all"], nmse_sig=sig_tr_adj, nmse_sig_test_noise=sig_te_adj,
                nmse_lost=res["nmse_lost"], eta_O_train=eta_O_tr, eta_O_test=eta_O_te
            ))

        k_raw = next((c["k"] for c in curve if c["nmse_all"] <= TAU), None)
        k_sig = next((c["k"] for c in curve if c["nmse_sig"] <= TAU), None)
        k_sig_te = next((c["k"] for c in curve if c["nmse_sig_test_noise"] <= TAU), None)
        out["axes"][ax] = dict(
            L_use=L_use,
            rho_train=rho_tr,
            rho_test_diag=rho_te,
            eta_train=eta_tr,
            eta_test_diag=eta_te,
            rms_train=rms_tr,
            rms_test=rms_te,
            energy_ratio_test_over_train=tot_te / tot_tr,
            floor_ratio_test_over_train=fl_sum_te / fl_sum_tr,
            k_raw=k_raw,
            k_sig_train_adj=k_sig,
            k_sig_test_adj_diag=k_sig_te,
            curve=curve,
        )
        log(
            f"  Axis {ax}: rho_tr={rho_tr} (diag rho_te={rho_te}) | eta_tr={100*eta_tr:.2f}% vs eta_te={100*eta_te:.2f}% | "
            f"test/train energy={tot_te/tot_tr:.2f}x, floor={fl_sum_te/fl_sum_tr:.2f}x | "
            f"k*(raw)={k_raw}, k*(train-adj)={k_sig}, k*(test-adj diag)={k_sig_te}"
        )

    (OUT / "berg_timeblock_full.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# ----------------------------------------------------------------------------- TASK 5: Causal FIR vs Two-sided FIR across all 8 cases
def task_causal(all_cases):
    log("\n=== TASK: CAUSAL FIR vs TWO-SIDED FIR ACROSS ALL 8 CASES ===")
    _verify_causal_applier()
    res = {}
    for cname, data in all_cases.items():
        t0 = time.time()
        cfg = data["cfg"]
        saved_path = RESULTS / "berg_full_grid" / f"{cname}.json"
        if not saved_path.exists():
            saved_path = RESULTS / "reconstruction" / f"{cname}.json"
        saved = json.loads(saved_path.read_text(encoding="utf-8"))
        L_paper = int(saved["L_sat"])
        n = len(data["names"])
        ks = sorted({r["k"] for r in saved["rows"] if r["method"] == "greedy"})
        # Include unit steps 1..9 on Route 345 & HBTA so causal crossing k* is exact on unit steps (e.g., k=7 on Route 345 y)
        if cname.startswith(("route345", "hbta")):
            ks = sorted(set(ks) | set(range(1, min(10, n))))
        # Use exact greedy order & noise parameters from saved JSON (or recompute identically)
        f, S, _ = welch_csd(data["train"], cfg["fs"], cfg["nperseg"], cfg["band"])
        lam, V = spectral_eigs_vecs(S)
        floor = noise_floor(lam)
        S_s, lam_s = signal_spectrum(lam, V, floor)
        mask = energy_mask(lam_s, 0.90)
        rho_max = int(spectral_rank(lam_s, EPS)[mask].max())
        eta_n = noise_share(floor, lam, n)
        name_to_idx = {nm: i for i, nm in enumerate(data["names"])}
        greedy_order = [name_to_idx[nm] for nm in saved["greedy_order"]]

        # Build lagged covariance for L_cov = L_paper (contains lags -2*L_paper .. +2*L_paper)
        C = lagged_cov(data["train"], L_paper)
        M_same_L = L_paper
        M_same_taps = 2 * L_paper  # 2*L+1 taps total, matching two-sided [-L, L]

        rows_out = []
        for k in ks:
            A = greedy_order[:k]
            eta_O = noise_share(floor, lam, n - k)
            # Two-sided (exact paper)
            r_two = fir_nmse_for_set(C, L_paper, A, data["test"], n, fir_from_cov_fast)
            sig_two = float(np.median([max(v - eta_O, 0.0) / (1.0 - eta_n) for v in r_two["nmse_all_records"]]))
            # Causal lags -L..0 (evaluated on [L, T-L] for exact same interior)
            r_cL = causal_fir_nmse(C, L_paper, M_same_L, A, data["test"], n, eval_margin=L_paper)
            sig_cL = float(np.median([max(v - eta_O, 0.0) / (1.0 - eta_n) for v in r_cL["nmse_all_records"]]))
            # Causal lags -2L..0 (same total taps 2L+1; evaluated on [2L, T-L] for consistent right margin)
            r_c2L = causal_fir_nmse(C, L_paper, M_same_taps, A, data["test"], n, eval_margin=L_paper)
            sig_c2L = float(np.median([max(v - eta_O, 0.0) / (1.0 - eta_n) for v in r_c2L["nmse_all_records"]]))
            rows_out.append(dict(
                k=k,
                two_sided_sig=sig_two, two_sided_raw=r_two["nmse_all"],
                causal_L_sig=sig_cL, causal_L_raw=r_cL["nmse_all"],
                causal_2L_sig=sig_c2L, causal_2L_raw=r_c2L["nmse_all"],
            ))

        k_two = next((r["k"] for r in rows_out if r["two_sided_sig"] <= TAU), None)
        k_cL = next((r["k"] for r in rows_out if r["causal_L_sig"] <= TAU), None)
        k_c2L = next((r["k"] for r in rows_out if r["causal_2L_sig"] <= TAU), None)
        k_two_raw = next((r["k"] for r in rows_out if r["two_sided_raw"] <= TAU), None)
        k_cL_raw = next((r["k"] for r in rows_out if r["causal_L_raw"] <= TAU), None)
        k_c2L_raw = next((r["k"] for r in rows_out if r["causal_2L_raw"] <= TAU), None)
        r_at_ktwo = next(r for r in rows_out if r["k"] == k_two)

        res[cname] = dict(
            L_paper=L_paper, rho_max=rho_max,
            k_two_sig=k_two, k_causal_L_sig=k_cL, k_causal_2L_sig=k_c2L,
            k_two_raw=k_two_raw, k_causal_L_raw=k_cL_raw, k_causal_2L_raw=k_c2L_raw,
            at_k_two=r_at_ktwo,
            rows=rows_out,
        )
        log(
            f"  {cname:18s} (L={L_paper:3d}, rho={rho_max:2d}): k* two-sided={k_two:2d} | causal(-L..0)={str(k_cL):>4s} | causal(-2L..0)={str(k_c2L):>4s} | "
            f"at k*={k_two}: two={100*r_at_ktwo['two_sided_sig']:5.2f}%, c(-L..0)={100*r_at_ktwo['causal_L_sig']:5.2f}%, c(-2L..0)={100*r_at_ktwo['causal_2L_sig']:5.2f}% ({time.time()-t0:.1f}s)"
        )

    (OUT / "causal_fir.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# ----------------------------------------------------------------------------- TASK 5b: Train-side bootstrap of rho_max
def task_train_boot(lumo, berg, B: int = 1000, seed: int = 2026):
    log(f"\n=== TASK: TRAIN-SIDE RECORD BOOTSTRAP OF rho_max (B={B}; LUMO & BERGSOYSUND) ===")
    cases = {}
    cases.update(lumo)
    cases.update(berg)
    rng = np.random.default_rng(seed)
    res = {"B": B, "seed": seed, "cases": {}}
    for cname, data in cases.items():
        cfg = data["cfg"]
        train = data["train"]
        n_rec = len(train)
        # Precompute per-record Welch CSDs (weighted by segment count K_r) once
        S_list, K_list = [], []
        for Y in train:
            _, Sr, Kr = welch_csd([Y], cfg["fs"], cfg["nperseg"], cfg["band"])
            S_list.append(Sr)
            K_list.append(Kr)
        S_stack = np.stack(S_list, axis=0)  # (n_rec, F, n, n)
        K_arr = np.asarray(K_list, dtype=float)
        # Full-sample check
        S_full = np.tensordot(K_arr, S_stack, axes=([0], [0])) / K_arr.sum()
        lam0, V0 = spectral_eigs_vecs(S_full)
        fl0 = noise_floor(lam0)
        _, lam_s0 = signal_spectrum(lam0, V0, fl0)
        rho_full = int(spectral_rank(lam_s0, EPS)[energy_mask(lam_s0, 0.90)].max())

        rhos = np.empty(B, dtype=int)
        # Flatten (n_rec, F*n*n) for BLAS matmul with bincount weights (zero-copy, ~50x faster than fancy indexing)
        n_f, n_ch = S_stack.shape[1], S_stack.shape[2]
        S_flat = np.ascontiguousarray(S_stack.reshape(n_rec, -1))
        for b in range(B):
            idx = rng.integers(0, n_rec, size=n_rec)
            w = np.bincount(idx, minlength=n_rec) * K_arr
            w /= w.sum()
            Sb = (w @ S_flat).reshape(n_f, n_ch, n_ch)
            lam = np.maximum(np.linalg.eigvalsh(Sb)[:, ::-1], 0.0)
            fl = noise_floor(lam)
            lam_s = np.maximum(lam - fl[:, None], 0.0)
            mask = energy_mask(lam_s, 0.90)
            rhos[b] = int(spectral_rank(lam_s, EPS)[mask].max())

        vals, cnts = np.unique(rhos, return_counts=True)
        dist = {int(v): int(c) for v, c in zip(vals, cnts)}
        ci95 = [int(np.percentile(rhos, 2.5)), int(np.median(rhos)), int(np.percentile(rhos, 97.5))]
        frac_exact = float(np.mean(rhos == rho_full))
        frac_pm1 = float(np.mean(np.abs(rhos - rho_full) <= 1))
        res["cases"][cname] = dict(
            n_train=n_rec,
            rho_full=rho_full,
            ci95=ci95,
            frac_exact=frac_exact,
            frac_within1=frac_pm1,
            distribution=dist,
        )
        log(f"  {cname:16s} (n_train={n_rec:3d}): rho_full={rho_full}, 95% CI=[{ci95[0]}, {ci95[2]}] (med={ci95[1]}), exact={100*frac_exact:.1f}%, within+-1={100*frac_pm1:.1f}%, dist={dist}")

    (OUT / "train_bootstrap.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# ----------------------------------------------------------------------------- TASK 6: Finer k grid & per-k LOO window tuning
def task_fine_and_L(all_cases):
    log("\n=== TASK: FINER UNIT-STEP k GRID & PER-k FIR WINDOW L TUNING ===")
    res = {"fine_grid": {}, "per_k_L_tuning": {}}

    # 1) Finer unit-step k grid for Route 345 and HBTA (LUMO and Bergsoysund already have unit steps)
    for cname, k_range in [("route345_y_foldA", range(1, 13)), ("route345_z_foldA", range(1, 9)), ("hbta_z_allUDS", range(1, 13))]:
        data = all_cases[cname]
        cfg = data["cfg"]
        saved = json.loads((RESULTS / "reconstruction" / f"{cname}.json").read_text(encoding="utf-8"))
        L_paper = int(saved["L_sat"])
        n = len(data["names"])
        f, S, _ = welch_csd(data["train"], cfg["fs"], cfg["nperseg"], cfg["band"])
        lam, V = spectral_eigs_vecs(S)
        floor = noise_floor(lam)
        S_s, lam_s = signal_spectrum(lam, V, floor)
        eta_n = noise_share(floor, lam, n)
        name_to_idx = {nm: i for i, nm in enumerate(data["names"])}
        greedy_order = [name_to_idx[nm] for nm in saved["greedy_order"]]
        C = lagged_cov(data["train"], L_paper)
        rows = []
        for k in k_range:
            A = greedy_order[:k]
            eta_O = noise_share(floor, lam, n - k)
            r = fir_nmse_for_set(C, L_paper, A, data["test"], n, fir_from_cov_fast)
            sig = float(np.median([max(v - eta_O, 0.0) / (1.0 - eta_n) for v in r["nmse_all_records"]]))
            rows.append(dict(k=k, nmse_sig=sig, nmse_all=r["nmse_all"], nmse_lost=r["nmse_lost"]))
        k_sig = next((r["k"] for r in rows if r["nmse_sig"] <= TAU), None)
        k_raw = next((r["k"] for r in rows if r["nmse_all"] <= TAU), None)
        res["fine_grid"][cname] = dict(k_sig_unit_grid=k_sig, k_raw_unit_grid=k_raw, rows=rows)
        log(f"  Fine unit grid {cname:18s}: k*_sig={k_sig}, k*_raw={k_raw} | " + ", ".join(f"k{r['k']}={100*r['nmse_sig']:.2f}%" for r in rows[:8]))

    # 2) Per-k LOO window L tuning across all 8 cases
    for cname, data in all_cases.items():
        t0 = time.time()
        cfg = data["cfg"]
        saved_path = RESULTS / "berg_full_grid" / f"{cname}.json"
        if not saved_path.exists():
            saved_path = RESULTS / "reconstruction" / f"{cname}.json"
        saved = json.loads(saved_path.read_text(encoding="utf-8"))
        L_paper = int(saved["L_sat"])
        L_grid = list(cfg["L_grid"])
        L_max = max(L_grid)
        n = len(data["names"])
        rho_max = int(saved["rho_max"]["sig"]["0.01"])
        ks_all = sorted({r["k"] for r in saved["rows"] if r["method"] == "greedy"})
        # Use exact same folds as run_analysis.py
        train = data["train"]
        folds = list(range(len(train))) if len(train) <= 5 else [int(i) for i in np.random.default_rng(7).choice(len(train), 5, replace=False)]
        covs = [lagged_cov([Y], L_max) for Y in train]
        Ns = np.array([Y.shape[1] - 2 * L_max for Y in train], float)
        C_full = sum(c * w for c, w in zip(covs, Ns)) / Ns.sum()

        f, S, _ = welch_csd(train, cfg["fs"], cfg["nperseg"], cfg["band"])
        lam, V = spectral_eigs_vecs(S)
        floor = noise_floor(lam)
        eta_n = noise_share(floor, lam, n)
        name_to_idx = {nm: i for i, nm in enumerate(data["names"])}
        greedy_order = [name_to_idx[nm] for nm in saved["greedy_order"]]

        # Evaluate LOO per k over all k up to max(k_sig+2, rho_max+2) to keep runtime reasonable while exact around k*
        k_cap = min(max(ks_all), max(rho_max + 3, 12))
        ks_eval = [k for k in ks_all if k <= k_cap]
        per_k_rows = []
        for k in ks_eval:
            A = greedy_order[:k]
            loo = {L: [] for L in L_grid}
            for i in folds:
                Ni = Ns.sum() - Ns[i]
                C_i = (C_full * Ns.sum() - covs[i] * Ns[i]) / Ni
                for L in L_grid:
                    loo[L].append(fir_nmse_for_set(sub_cov(C_i, L_max, L), L, A, [train[i]], n, fir_from_cov_fast)["nmse_all"])
            loo_meds = [float(np.median(loo[L])) for L in L_grid]
            L_best = int(L_grid[int(np.argmin(loo_meds))])
            eta_O = noise_share(floor, lam, n - k)
            r_best = fir_nmse_for_set(sub_cov(C_full, L_max, L_best), L_best, A, data["test"], n, fir_from_cov_fast)
            sig_best = float(np.median([max(v - eta_O, 0.0) / (1.0 - eta_n) for v in r_best["nmse_all_records"]]))
            r_fixed = fir_nmse_for_set(sub_cov(C_full, L_max, L_paper), L_paper, A, data["test"], n, fir_from_cov_fast)
            sig_fixed = float(np.median([max(v - eta_O, 0.0) / (1.0 - eta_n) for v in r_fixed["nmse_all_records"]]))
            per_k_rows.append(dict(
                k=k, L_tuned=L_best, L_fixed=L_paper,
                nmse_sig_tuned=sig_best, nmse_all_tuned=r_best["nmse_all"],
                nmse_sig_fixed=sig_fixed, nmse_all_fixed=r_fixed["nmse_all"],
            ))
        k_sig_fixed = next((r["k"] for r in per_k_rows if r["nmse_sig_fixed"] <= TAU), None)
        k_sig_tuned = next((r["k"] for r in per_k_rows if r["nmse_sig_tuned"] <= TAU), None)
        k_raw_fixed = next((r["k"] for r in per_k_rows if r["nmse_all_fixed"] <= TAU), None)
        k_raw_tuned = next((r["k"] for r in per_k_rows if r["nmse_all_tuned"] <= TAU), None)
        res["per_k_L_tuning"][cname] = dict(
            rho_max=rho_max, L_fixed=L_paper,
            k_sig_fixed=k_sig_fixed, k_sig_tuned=k_sig_tuned,
            k_raw_fixed=k_raw_fixed, k_raw_tuned=k_raw_tuned,
            L_per_k={str(r["k"]): r["L_tuned"] for r in per_k_rows},
            rows=per_k_rows,
        )
        log(
            f"  Per-k L tuning {cname:18s}: L_fixed={L_paper:3d} -> k*_sig fixed={k_sig_fixed} vs tuned={k_sig_tuned} "
            f"(raw fixed={k_raw_fixed} vs tuned={k_raw_tuned}) | L(k)={res['per_k_L_tuning'][cname]['L_per_k']} ({time.time()-t0:.1f}s)"
        )

    (OUT / "fine_grid_and_L.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main():
    tasks = set(sys.argv[1:]) if len(sys.argv) > 1 else {"subspace", "hbta", "route345", "berg_tb", "causal", "train_boot", "fine_and_L"}
    t0 = time.time()

    need_all = bool(tasks & {"causal", "fine_and_L"})
    r345 = get_route345_cases() if (need_all or bool(tasks & {"subspace", "route345"})) else None
    hbta = get_hbta_case() if (need_all or bool(tasks & {"subspace", "hbta"})) else None
    lumo = get_lumo_cases() if (need_all or "train_boot" in tasks) else None
    berg = get_berg_cases() if (need_all or bool(tasks & {"subspace", "train_boot"})) else None

    if "subspace" in tasks:
        task_subspace(berg, r345, hbta)
    if "hbta" in tasks:
        task_hbta(hbta)
    if "route345" in tasks:
        task_route345(r345)
    if "berg_tb" in tasks:
        task_berg_tb()
    if "train_boot" in tasks:
        task_train_boot(lumo, berg)
    if need_all:
        all_cases = {}
        all_cases.update(lumo)
        all_cases.update(berg)
        all_cases.update(r345)
        all_cases["hbta_z_allUDS"] = hbta
        if "causal" in tasks:
            task_causal(all_cases)
        if "fine_and_L" in tasks:
            task_fine_and_L(all_cases)

    log(f"\nAll requested tasks {sorted(tasks)} completed in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
