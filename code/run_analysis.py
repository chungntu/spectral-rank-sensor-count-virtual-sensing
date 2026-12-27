"""Compare spectral rank with the sensor count required for reconstruction.

Analysis steps:
  * noise floor sigma2(f) per bin -> signal-only spectrum, rho_s, beta_s, unpredictable share eta_O of a lost set; NMSE reported raw and signal-corrected
  * FIR window chosen by saturation of the a priori multi-lag index r_lag(L) on the greedy k=4 set (L_sat), realised NMSE also swept over L
  * record-level bootstrap (2000) for median NMSE per k and for k_need
  * Route 345 second fold, HBTA trained on P1+P2 (rank over operating conditions), HBTA input-rank check with the shaker channel 'AS'
Usage: python run_analysis.py route345 | hbta | lumo | bergsoysund      -> results/reconstruction/<case>.json + .png
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "shared"))
import loaders  # noqa: E402
from spectral_fir import (beta_curve, bootstrap_k_need, energy_mask, fdd_peak_count, fir_from_cov_fast, fir_nmse_for_set, greedy_sensors,  # noqa: E402
                        noise_floor, noise_share, pod_qr_sensors, point_residual, qr_pivot_sensors, signal_spectrum, spectral_eigs_vecs,
                        spectral_rank, sub_cov, welch_csd)
from fir_index import lagged_cov  # noqa: E402
from recoverability_core import bandpass  # noqa: E402

OUT = loaders.RESULTS / "reconstruction"
EPS = (1e-2, 1e-3)
TAUS = (0.05, 0.01)
L_REF = 8
CFG = {
    "route345": dict(fs=128.0, nperseg=512, band=(0.5, 25.0), L_grid=[8, 16, 32, 64, 128], k_list=[1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20], n_random=10, mode_sep_hz=0.5,
                     known_modes="3 (3.85 / 8.10 / 12.50 Hz dataset documentation)"),
    "hbta": dict(fs=100.0, nperseg=1024, band=(0.5, 40.0), L_grid=[8, 16, 32, 64, 128], k_list=[1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 30], n_random=5, mode_sep_hz=0.3,
                 known_modes=None),
    "lumo": dict(fs=206.4516129032258 / 4, nperseg=512, band=(0.5, 20.0), L_grid=[8, 16, 32, 64], k_list=[1, 2, 3, 4, 5, 6, 7, 8], n_random=10, mode_sep_hz=0.2,
                 known_modes=None),
    "bergsoysund": dict(fs=10.0, nperseg=2048, band=(0.02, 4.9), L_grid=[8, 20, 40, 100, 200, 400], k_list=[1, 2, 3, 4, 5, 6, 8, 10, 12], n_random=5, mode_sep_hz=0.01,
                        known_modes="50 mode 0.097-4.35 Hz (mô hình modal)"),
}


def log(msg):
    print(msg, flush=True)


def analyse(case, names, train, tests, cfg, test_meta=None, extra=None):
    t0 = time.time(); n = train[0].shape[0]; fs, band = cfg["fs"], cfg["band"]
    k_list = [k for k in cfg["k_list"] if k <= n - 1]; L_grid = list(cfg["L_grid"]); L_max = max(L_grid)
    groups = list(tests.keys()); g0 = groups[0]
    # ---------------------------------------------------------------- spectra, noise floor, ranks, bounds
    f, S, nseg = welch_csd(train, fs, cfg["nperseg"], band)
    lam, V = spectral_eigs_vecs(S); floor = noise_floor(lam); S_s, lam_s = signal_spectrum(lam, V, floor)
    mask_raw = energy_mask(lam); mask_s = energy_mask(lam_s); all_bins = np.ones(len(f), bool)
    rho_raw = {f"{e:g}": spectral_rank(lam, e) for e in EPS}; rho_s = {f"{e:g}": spectral_rank(lam_s, e) for e in EPS}
    beta_raw = beta_curve(lam); beta_s = beta_curve(lam_s); beta_raw_mask = beta_curve(lam, mask_raw); beta_s_mask = beta_curve(lam_s, mask_s)
    eta_n = noise_share(floor, lam, n)
    fdd6, pk6 = fdd_peak_count(f, lam_s, 6.0, cfg["mode_sep_hz"]); fdd10, pk10 = fdd_peak_count(f, lam_s, 10.0, cfg["mode_sep_hz"])
    log(f"\n[{case}] n={n} train={len(train)} F={len(f)} segments={nseg} energy bins raw/signal={int(mask_raw.sum())}/{int(mask_s.sum())} noise share={eta_n:.4f} ({time.time() - t0:.0f}s)")
    for e in EPS:
        log(f"   rho eps={e:g}: raw max/med={int(rho_raw[f'{e:g}'][mask_raw].max())}/{np.median(rho_raw[f'{e:g}'][mask_raw]):.0f}  signal max/med={int(rho_s[f'{e:g}'][mask_s].max())}/{np.median(rho_s[f'{e:g}'][mask_s]):.0f}")
    log("   beta raw: " + " ".join(f"k{k}={beta_raw[k]:.3g}" for k in (1, 2, 3, 4, 6, 8, 12, 16, 20, 30) if k <= n)
        + " | signal: " + " ".join(f"k{k}={beta_s[k]:.3g}" for k in (1, 2, 3, 4, 6, 8, 12, 16, 20, 30) if k <= n))
    log(f"   FDD peaks on signal lam_1: 6 dB -> {fdd6} {np.round(pk6, 2).tolist()[:25]} | 10 dB -> {fdd10}")
    # ---------------------------------------------------------------- sensor orders (on the signal spectrum)
    t1 = time.time(); greedy, gres = greedy_sensors(S_s, mask_s, max(k_list), names)
    spod = qr_pivot_sensors(S_s, lam_s, mask_s)
    covs = [lagged_cov([Y], L_max) for Y in train]; Ns = np.array([Y.shape[1] - 2 * L_max for Y in train], float)
    C_full = sum(c * w for c, w in zip(covs, Ns)) / Ns.sum(); C0 = C_full[2 * L_max]; pod = pod_qr_sensors(C0)
    log(f"   greedy ({time.time() - t1:.0f}s): {[names[i] for i in greedy]}")
    log(f"   SPOD-QR: {[names[i] for i in spod[:max(k_list)]]} | POD-QR: {[names[i] for i in pod[:max(k_list)]]}")
    rest = lambda A: np.array([i for i in range(n) if i not in set(A)])
    tr_all = float(np.trace(C0))
    # ---------------------------------------------------------------- L sweep: a priori r_lag(L) and realised NMSE for greedy k in {2,4,8}
    sweep = {}
    for k in [k for k in (2, 4, 8) if k in k_list]:
        A = greedy[:k]; O = rest(A); trO = float(np.trace(C0[np.ix_(O, O)]))
        row = dict(L=L_grid, r_lag_all=[], nmse_all_healthy=[], r_spec_all=point_residual(S, A, all_bins)[0], r_spec_sig_all=point_residual(S_s, A, all_bins)[0],
                   eta_O=noise_share(floor, lam, len(O)))
        for L in L_grid:
            res = fir_nmse_for_set(sub_cov(C_full, L_max, L), L, A, tests[g0], n, fir_from_cov_fast)
            row["r_lag_all"].append(res["r_lag_all"]); row["nmse_all_healthy"].append(res["nmse_all"])
        sweep[k] = row
        log(f"   L sweep k={k}: r_lag_all " + " ".join(f"L{L}={v:.4f}" for L, v in zip(L_grid, row["r_lag_all"])) + f" | r_spec={row['r_spec_all']:.4f} (signal {row['r_spec_sig_all']:.4f}, eta_O={row['eta_O']:.4f})"
            + " | realised " + " ".join(f"L{L}={v:.4f}" for L, v in zip(L_grid, row["nmse_all_healthy"])))
    k_ref = 4 if 4 in sweep else min(sweep)
    r = np.array(sweep[k_ref]["r_lag_all"]); ok = np.flatnonzero(r <= 1.10 * r[-1])
    L_sat = L_grid[int(ok[0])] if len(ok) else L_max; saturated = bool(len(ok) and ok[0] < len(L_grid) - 1)
    log(f"   L_sat = {L_sat} (k={k_ref}; saturated within grid: {saturated}); L_ref = {L_REF}")
    # ---------------------------------------------------------------- L by leave-one-training-record-out (blind w.r.t. the test records)
    A4 = greedy[:k_ref]
    folds = list(range(len(train))) if len(train) <= 5 else [int(i) for i in np.random.default_rng(7).choice(len(train), 5, replace=False)]
    loo = {L: [] for L in L_grid}
    for i in folds:
        Ni = Ns.sum() - Ns[i]; C_i = (C_full * Ns.sum() - covs[i] * Ns[i]) / Ni
        for L in L_grid:
            loo[L].append(fir_nmse_for_set(sub_cov(C_i, L_max, L), L, A4, [train[i]], n, fir_from_cov_fast)["nmse_all"])
    loo_curve = [float(np.median(loo[L])) for L in L_grid]; L_loo = L_grid[int(np.argmin(loo_curve))]
    L_main = L_loo
    log(f"   LOO on {len(folds)} training records (greedy k={k_ref}): " + " ".join(f"L{L}={v:.4f}" for L, v in zip(L_grid, loo_curve)) + f" -> L_loo = {L_loo}; main run at L = {L_main}")
    # ---------------------------------------------------------------- main blind run at L_main (+ greedy at L_ref)
    C_sat = sub_cov(C_full, L_max, L_main); C_ref = sub_cov(C_full, L_max, L_REF); L_sat_apriori = L_sat; L_sat = L_main
    rng = np.random.default_rng(0); rows = []
    for k in k_list:
        sets = {"greedy": greedy[:k], "spod_qr": spod[:k], "pod_qr": pod[:k]}
        for i in range(cfg["n_random"]):
            sets[f"random_{i}"] = sorted(int(j) for j in rng.choice(n, k, replace=False))
        for method, A in sets.items():
            O = rest(A); eta_O = noise_share(floor, lam, len(O))
            row = dict(k=k, method=method, sensors=[names[i] for i in A], beta_raw=float(beta_raw[k]), beta_sig=float(beta_s[k]), eta_O=eta_O,
                       r_spec_all=point_residual(S, A, all_bins)[0], r_spec_sig_all=point_residual(S_s, A, all_bins)[0], groups={})
            gsel = groups if method == "greedy" else [g for g in groups if g.startswith("healthy")]
            for g in gsel:
                res = fir_nmse_for_set(C_sat, L_sat, A, tests[g], n, fir_from_cov_fast)
                pc = res.pop("per_channel")
                res["per_channel_max"] = float(max(pc.values())) if pc else 0.0; res["per_channel_median"] = float(np.median(list(pc.values()))) if pc else 0.0
                res["per_channel"] = pc if method == "greedy" else None
                sig = [max(v - eta_O, 0.0) / (1.0 - eta_n) for v in res["nmse_all_records"]]
                res["nmse_sig_records"] = sig; res["nmse_sig"] = float(np.median(sig))
                row["groups"][g] = res
            if method == "greedy":
                res8 = fir_nmse_for_set(C_ref, L_REF, A, tests[g0], n, fir_from_cov_fast)
                row["ref_L8"] = dict(nmse_all=res8["nmse_all"], r_lag_all=res8["r_lag_all"])
            rows.append(row)
        rg = [r for r in rows if r["k"] == k and r["method"] == "greedy"][0]
        rnd = [r["groups"][g0]["nmse_all"] for r in rows if r["k"] == k and r["method"].startswith("random")]
        m_of = lambda m: [r for r in rows if r["k"] == k and r["method"] == m][0]["groups"][g0]["nmse_all"]
        log(f"   k={k:2d} beta raw/sig={beta_raw[k]:.4f}/{beta_s[k]:.4f} eta_O={rg['eta_O']:.4f} | greedy L{L_sat}: r_spec={rg['r_spec_all']:.4f} r_lag={rg['groups'][g0]['r_lag_all']:.4f} "
            f"FIR[{g0}]={rg['groups'][g0]['nmse_all']:.4f} (sig {rg['groups'][g0]['nmse_sig']:.4f}; L8 {rg['ref_L8']['nmse_all']:.4f}) | spod {m_of('spod_qr'):.4f} pod {m_of('pod_qr'):.4f} random {np.median(rnd):.4f}"
            + "".join(f" | {g}: {rg['groups'][g]['nmse_all']:.4f} (sig {rg['groups'][g]['nmse_sig']:.4f})" for g in groups[1:]))
    # ---------------------------------------------------------------- k_need + bootstrap (greedy)
    k_need, boot = {}, {}
    for g in groups:
        E_raw = np.array([[r["groups"][g]["nmse_all_records"] for r in rows if r["k"] == k and r["method"] == "greedy"][0] for k in k_list])
        E_sig = np.array([[r["groups"][g]["nmse_sig_records"] for r in rows if r["k"] == k and r["method"] == "greedy"][0] for k in k_list])
        for tau in TAUS:
            for kind, E in (("raw", E_raw), ("sig", E_sig)):
                med = np.median(E, axis=1); hit = [k for k, v in zip(k_list, med) if v <= tau]
                k_need[f"{g}|{kind}|tau={tau}"] = (min(hit) if hit else None)
        boot[g] = dict(raw=bootstrap_k_need(E_raw, k_list, TAUS), sig=bootstrap_k_need(E_sig, k_list, TAUS))
    k_need_beta = {f"{kind}|tau={tau}": int(np.argmax(b <= tau)) for tau in TAUS for kind, b in (("raw", beta_raw), ("sig", beta_s))}
    out = dict(case=case, n=n, names=list(names), fs=fs, nperseg=cfg["nperseg"], band=list(band), L_grid=L_grid, L_sat=L_main, L_sat_apriori=L_sat_apriori,
               L_saturated=saturated, L_loo=L_loo, loo_curve=loo_curve, loo_folds=len(folds), L_ref=L_REF,
               n_train=len(train), n_test={g: len(v) for g, v in tests.items()}, test_meta=test_meta, f=f.tolist(), lam=lam.tolist(), lam_sig=lam_s.tolist(),
               floor=floor.tolist(), mask_raw=mask_raw.tolist(), mask_sig=mask_s.tolist(), eta_n=eta_n,
               rho_raw={e: v.tolist() for e, v in rho_raw.items()}, rho_sig={e: v.tolist() for e, v in rho_s.items()},
               rho_max={"raw": {e: int(v[mask_raw].max()) for e, v in rho_raw.items()}, "sig": {e: int(v[mask_s].max()) for e, v in rho_s.items()}},
               rho_med={"raw": {e: float(np.median(v[mask_raw])) for e, v in rho_raw.items()}, "sig": {e: float(np.median(v[mask_s])) for e, v in rho_s.items()}},
               beta_raw=beta_raw.tolist(), beta_sig=beta_s.tolist(), beta_raw_mask=beta_raw_mask.tolist(), beta_sig_mask=beta_s_mask.tolist(),
               fdd={"6dB": fdd6, "6dB_peaks": pk6, "10dB": fdd10, "10dB_peaks": pk10}, known_modes=cfg.get("known_modes"),
               greedy_order=[names[i] for i in greedy], greedy_residual=gres, spod_qr_order=[names[i] for i in spod], pod_qr_order=[names[i] for i in pod],
               L_sweep={str(k): v for k, v in sweep.items()}, rows=rows, k_need=k_need, k_need_beta=k_need_beta, bootstrap=boot, extra=extra, elapsed_s=time.time() - t0)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / f"{case}.json", "w"), indent=1)
    figure(out, OUT / f"{case}.png")
    log(f"   k_need: {k_need}")
    log(f"   k_need_beta: {k_need_beta} | rho_max: {out['rho_max']} | FDD: {out['fdd']['6dB']}/{out['fdd']['10dB']} | {time.time() - t0:.0f}s")
    return out


def figure(out, path):
    f = np.array(out["f"]); lam = np.array(out["lam"]); lam_s = np.array(out["lam_sig"]); floor = np.array(out["floor"]); mask = np.array(out["mask_sig"])
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))
    a = ax[0, 0]; a.plot(f, 10 * np.log10(np.maximum(lam[:, :6], 1e-300)), lw=0.8); a.plot(f, 10 * np.log10(np.maximum(floor, 1e-300)), "k--", lw=1, label="noise floor")
    y0, y1 = a.get_ylim(); a.fill_between(f, y0, y1, where=mask, color="k", alpha=0.06, label="90 % signal-energy bins"); a.set_xlabel("f [Hz]"); a.set_ylabel("lambda_i(f) [dB]")
    a.set_title(f"{out['case']}: leading eigenvalues; noise share {out['eta_n']:.3f}"); a.legend(fontsize=7)
    a = ax[0, 1]; tr = lam_s.sum(axis=1)
    a.step(f, out["rho_raw"]["0.01"], where="mid", lw=0.8, color="C0", alpha=0.5, label="rho raw, eps=1e-2"); a.step(f, out["rho_sig"]["0.01"], where="mid", lw=1.0, color="C3", label="rho signal, eps=1e-2")
    a.step(f, out["rho_sig"]["0.001"], where="mid", lw=0.8, color="C1", alpha=0.7, label="rho signal, eps=1e-3")
    a.plot(f, tr / tr.max() * max(1, max(out["rho_sig"]["0.001"])), color="k", alpha=0.3, lw=0.8, label="tr S_signal (scaled)")
    a.set_xlabel("f [Hz]"); a.set_ylabel("spectral rank"); a.set_title(f"rank: signal max/med {out['rho_max']['sig']['0.01']}/{out['rho_med']['sig']['0.01']:.0f}; FDD {out['fdd']['6dB']}/{out['fdd']['10dB']} (6/10 dB)"); a.legend(fontsize=7)
    a = ax[1, 0]; ks = sorted({r["k"] for r in out["rows"]}); g0 = list(out["n_test"].keys())[0]
    row = lambda k, m: [r for r in out["rows"] if r["k"] == k and r["method"] == m][0]
    a.plot(np.arange(len(out["beta_raw"])), np.maximum(out["beta_raw"], 1e-6), "k-", label="beta_k raw")
    a.plot(np.arange(len(out["beta_sig"])), np.maximum(out["beta_sig"], 1e-6), "k--", label="beta_k signal")
    a.plot(ks, [max(row(k, "greedy")["beta_sig"] + row(k, "greedy")["eta_O"], 1e-6) for k in ks], "k:", label="beta_k signal + eta_O (floor-aware bound)")
    a.plot(ks, [row(k, "greedy")["groups"][g0]["nmse_all"] for k in ks], "o-", color="C3", ms=4, label=f"greedy FIR L={out['L_sat']} [{g0}] raw")
    a.plot(ks, [max(row(k, "greedy")["groups"][g0]["nmse_sig"], 1e-6) for k in ks], "o--", color="C3", ms=3, alpha=0.6, label="greedy, signal-corrected")
    a.plot(ks, [row(k, "greedy")["ref_L8"]["nmse_all"] for k in ks], "v-", color="C1", ms=3, lw=0.8, label="greedy FIR L=8")
    a.plot(ks, [row(k, "greedy")["r_spec_all"] for k in ks], "-.", color="C3", lw=0.8, label="greedy r_spec (a priori, infinite window)")
    a.plot(ks, [row(k, "spod_qr")["groups"][g0]["nmse_all"] for k in ks], "s-", color="C0", ms=3, lw=0.8, label="SPOD-QR")
    a.plot(ks, [row(k, "pod_qr")["groups"][g0]["nmse_all"] for k in ks], "d-", color="C2", ms=3, lw=0.8, label="POD-QR")
    a.plot(ks, [np.median([r["groups"][g0]["nmse_all"] for r in out["rows"] if r["k"] == k and r["method"].startswith("random")]) for k in ks], "x:", color="0.5", label="random (median)")
    for g in list(out["n_test"].keys())[1:]:
        a.plot(ks, [row(k, "greedy")["groups"][g]["nmse_all"] for k in ks], "-.", ms=3, lw=0.9, label=f"greedy [{g}]")
    for tau in TAUS:
        a.axhline(tau, color="0.75", lw=0.6)
    a.set_yscale("log"); a.set_xlabel("number of point sensors k"); a.set_ylabel("NMSE over all channels"); a.legend(fontsize=6, ncol=2); a.set_ylim(bottom=max(1e-6, a.get_ylim()[0]))
    a.set_title(f"k_need(0.05) raw={out['k_need'].get(g0 + '|raw|tau=0.05')} sig={out['k_need'].get(g0 + '|sig|tau=0.05')}; k_beta sig={out['k_need_beta']['sig|tau=0.05']}")
    a = ax[1, 1]
    for k, v in out["L_sweep"].items():
        l, = a.plot(v["L"], v["r_lag_all"], "o-", ms=4, label=f"k={k}: r_lag(L) a priori")
        a.plot(v["L"], v["nmse_all_healthy"], "s--", ms=3, color=l.get_color(), alpha=0.7, label=f"k={k}: realised NMSE(L)")
        a.axhline(v["r_spec_all"], color=l.get_color(), lw=0.6, ls=":")
    a.axvline(out["L_sat"], color="k", lw=0.8); a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("FIR half-window L [samples]"); a.set_ylabel("NMSE (all channels)")
    a.set_title(f"window sweep; dotted = r_spec (L -> inf); L_sat = {out['L_sat']}"); a.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


# ----------------------------------------------------------------------------- structures
def run_route345():
    cfg = CFG["route345"]; xy, names, recs = loaders.load_route345()
    for fold, (tr_state, te_state) in {"foldA": ("baseline_1", "baseline_2"), "foldB": ("baseline_2", "baseline_1")}.items():
        for ax in ("y", "z"):
            train = [r["Y"][ax] for r in recs if r["state"] == tr_state]
            tests = {"healthy_heldout": [r["Y"][ax] for r in recs if r["state"] == te_state], "damage": [r["Y"][ax] for r in recs if r["state"].startswith("damage")]}
            meta = {"healthy_heldout": [dict(name=f"{r['state']}/{r['test']}") for r in recs if r["state"] == te_state],
                    "damage": [dict(name=f"{r['state']}/{r['test']}") for r in recs if r["state"].startswith("damage")]}
            analyse(f"route345_{ax}_{fold}", names, train, tests, cfg, test_meta=meta)


def hbta_input_rank(recs, names, cfg):
    """Per-record spectral rank of single-sweep records and coherence between the shaker channel AS and the response."""
    fs, band = cfg["fs"], cfg["band"]; out = {}
    for rec in [r for r in recs if r["name"] in ("MVS_P1_UDS_SM_Y_01", "MVS_P1_UDS_SM_Z_01", "MVS_P2_UDS_NM_Z_01", "MVS_P2_UDS_SM_Z_01")]:
        Y = rec["Y"]; f, S, _ = welch_csd([Y], fs, cfg["nperseg"], band); lam, V = spectral_eigs_vecs(S); floor = noise_floor(lam)
        S_s, lam_s = signal_spectrum(lam, V, floor); mask = energy_mask(lam_s); rho = spectral_rank(lam_s, 1e-2)[mask]; rho3 = spectral_rank(lam_s, 1e-3)[mask]
        AS = loaders.hbta_shaker_force(rec["name"]); AS = bandpass(AS - AS.mean(), fs, band[0], band[1])
        Z = np.vstack([AS[None, :], Y]); f2, S2, _ = welch_csd([Z], fs, cfg["nperseg"], band)
        s00 = S2[:, 0, 0].real; sjj = np.einsum("fii->fi", S2[:, 1:, 1:]).real; s0j = S2[:, 1:, 0]
        coh = np.abs(s0j) ** 2 / np.maximum(s00[:, None] * sjj, 1e-300)                                    # (F, n) ordinary coherence AS -> channel
        coh_w = (coh * sjj).sum(axis=1) / np.maximum(sjj.sum(axis=1), 1e-300)                                 # energy-weighted over channels
        v1 = V[:, :, 0]; s0u = np.einsum("fi,fi->f", v1.conj(), s0j); coh_u = np.abs(s0u) ** 2 / np.maximum(s00 * lam[:, 0], 1e-300)   # AS -> first SPOD coefficient
        out[rec["name"]] = dict(rho_sig_max=int(rho.max()), rho_sig_median=float(np.median(rho)), frac_rank1=float(np.mean(rho == 1)), rho_1e3_median=float(np.median(rho3)),
                                coherence_AS_energy_weighted=float(np.average(coh_w[mask], weights=sjj.sum(axis=1)[mask])),
                                coherence_AS_first_spod=float(np.average(coh_u[mask], weights=lam[mask, 0])), n_energy_bins=int(mask.sum()))
        log(f"   input-rank {rec['name']}: rho_sig max/med={rho.max()}/{np.median(rho):.0f} frac(rho=1)={np.mean(rho == 1):.2f} | coh(AS->y) energy-weighted={out[rec['name']]['coherence_AS_energy_weighted']:.2f} coh(AS->SPOD1)={out[rec['name']]['coherence_AS_first_spod']:.2f}")
    return out


def run_hbta():
    cfg = CFG["hbta"]; xyz, names, recs = loaders.load_hbta("z")
    uds = lambda r: r["state"] == "UDS"; rep = lambda r, s: r["name"].endswith(s)
    extra = hbta_input_rank(recs, names, cfg)
    cases = {
        "P1": ([r for r in recs if uds(r) and r["shaker"] == "P1" and rep(r, "_01")],
               {"healthy_P1_rep2": [r for r in recs if uds(r) and r["shaker"] == "P1" and rep(r, "_02")], "healthy_P2": [r for r in recs if uds(r) and r["shaker"] == "P2"],
                "damage_P1": [r for r in recs if not uds(r) and r["shaker"] == "P1"], "damage_P2": [r for r in recs if not uds(r) and r["shaker"] == "P2"]}),
        "allUDS": ([r for r in recs if uds(r) and rep(r, "_01")],
                   {"healthy_rep2": [r for r in recs if uds(r) and rep(r, "_02")], "damage_P1": [r for r in recs if not uds(r) and r["shaker"] == "P1"],
                    "damage_P2": [r for r in recs if not uds(r) and r["shaker"] == "P2"]}),
    }
    for case, (tr, te) in cases.items():
        log(f"HBTA case {case}: train {[r['name'] for r in tr]}")
        analyse(f"hbta_z_{case}", names, [r["Y"] for r in tr], {g: [r["Y"] for r in v] for g, v in te.items()}, cfg,
                test_meta={g: [dict(name=r["name"], state=r["state"], shaker=r["shaker"], mode=r["mode"], direction=r["direction"]) for r in v] for g, v in te.items()},
                extra=extra if case == "P1" else None)


def run_lumo():
    cfg = CFG["lumo"]; meta = loaders.lumo_meta(); keep, dropped, flags = loaders.lumo_screen(meta)
    log(f"LUMO screen: kept {len(keep)} / {len(meta)} blocks; per-channel flags {flags}")
    rng = np.random.default_rng(24); healthy = [m for m in keep if m["state"] == "healthy"]
    train_m = list(rng.choice([m for m in healthy if m["month"] in ("2020-08", "2020-09")], 40, replace=False)); tn = {m["name"] for m in train_m}
    test_m = {"healthy_other_months": [], "damage_sev1": [], "damage_sev3": []}
    for month in sorted({m["month"] for m in healthy}):
        if month in ("2020-08", "2020-09"):
            continue
        cand = [m for m in healthy if m["month"] == month and m["name"] not in tn]
        test_m["healthy_other_months"] += list(rng.choice(cand, min(5, len(cand)), replace=False))
    for dam in ("DAM3", "DAM4", "DAM6"):
        for sev in (1, 3):
            cand = [m for m in keep if m["dam"] == dam and m["sev"] == sev]
            test_m[f"damage_sev{sev}"] += list(rng.choice(cand, min(5, len(cand)), replace=False))
    t0 = time.time(); train = [loaders.load_lumo_block(m["file"]) for m in train_m]
    tests = {g: [loaders.load_lumo_block(m["file"]) for m in ms] for g, ms in test_m.items()}
    log(f"LUMO loaded {len(train)} train + {sum(len(v) for v in tests.values())} test blocks in {time.time() - t0:.0f}s")
    names = [f"ML{i + 1}(z={z:.2f})" for i, z in enumerate(loaders.LUMO_Z)]
    tmeta = {g: [dict(name=m["name"], month=m["month"], temp=m["temp"], dam=m["dam"], sev=m["sev"]) for m in ms] for g, ms in test_m.items()}
    for ax in ("x", "y"):
        analyse(f"lumo_{ax}", names, [b[ax] for b in train], {g: [b[ax] for b in v] for g, v in tests.items()}, cfg, test_meta=tmeta)


def run_bergsoysund():
    cfg = CFG["bergsoysund"]; xyz, sensors, recs = loaders.load_bergsoysund(n_train=100, n_test=50, seed=0, band=cfg["band"], decim=1)
    tr = [r for r in recs if r["split"] == "train"]; te = [r for r in recs if r["split"] == "test"]
    log(f"Bergsoysund: {len(tr)} train, {len(te)} test records")
    tmeta = {"healthy_heldout": [dict(name=r["name"], wind_U=r["wind_U"], wave_h=r["wave_h"]) for r in te]}
    for ax in ("x", "y", "z"):
        analyse(f"bergsoysund_{ax}", sensors, [r["Y"][ax] for r in tr], {"healthy_heldout": [r["Y"][ax] for r in te]}, cfg, test_meta=tmeta)


if __name__ == "__main__":
    which = sys.argv[1]; t0 = time.time()
    {"route345": run_route345, "hbta": run_hbta, "lumo": run_lumo, "bergsoysund": run_bergsoysund}[which]()
    log(f"done {which} in {time.time() - t0:.0f}s")
