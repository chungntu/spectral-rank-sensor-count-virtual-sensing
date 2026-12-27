"""Covariance-driven stochastic subspace identification on the healthy training records.

Outputs per case (results/modal/<case>.json, <case>.png):
  - the stable-mode list (f, zeta, presence across model orders, mean MAC within the cluster)
  - counts under a strict and a loose stabilisation rule
  - the FDD 6/10 dB counts copied from results/reconstruction/<case>.json for side-by-side comparison
Finally summary.md / summary.json recompute Spearman(k_need, n_modes) and criterion (b) with the SSI count.

Usage:  python ssi_cov_modes.py <route345|hbta|lumo|bergsoysund|summary|all>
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
from scipy.fft import next_fast_len, irfft, rfft
from scipy.linalg import eig, lstsq, svd

import loaders

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "results" / "modal"
RECONSTRUCTION = ROOT / "results" / "reconstruction"
OUT.mkdir(parents=True, exist_ok=True)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- configuration
# i          : block rows of the Toeplitz matrix; i/fs should span several periods of the lowest mode of interest
# n_ref      : reference channels (SSI-cov/ref) chosen by descending band RMS, to keep the SVD affordable
# orders     : model orders swept for the stabilisation diagram
# f_lo, f_hi : the analysis band used for reconstruction -- modes outside it are not counted
# zeta_max   : damping above this is treated as a numerical/noise pole
CFG = {
    "route345":    dict(fs=128.0, i=120, n_ref=12, orders=range(4, 81, 2), f_lo=0.5,  f_hi=25.0, zeta_max=0.15),
    "hbta":        dict(fs=100.0, i=100, n_ref=12, orders=range(4, 81, 2), f_lo=0.5,  f_hi=40.0, zeta_max=0.15),
    "lumo":        dict(fs=206.4516129032258 / 4, i=96, n_ref=9, orders=range(4, 61, 2), f_lo=0.5, f_hi=20.0, zeta_max=0.15),
    "bergsoysund": dict(fs=10.0, i=160, n_ref=14, orders=range(4, 121, 2), f_lo=0.02, f_hi=4.9, zeta_max=0.20),
}

# Stabilisation tolerances, compared against the nearest pole of the previous order.  Three rules are
# reported rather than one: the sensitivity of 'modes in band' to the counting rule is exactly the
# weakness this script exists to quantify.  A is the textbook-tight rule (Reynders & De Roeck);
# B relaxes only damping, which scatters under transient excitation (truck passages, sine sweeps)
# while frequency and mode shape stay put; C relaxes everything.
RULES = {
    "A_tight":    dict(df=0.01, dz=0.05, mac=0.98, presence=0.5),
    "B_standard": dict(df=0.01, dz=0.20, mac=0.98, presence=0.5),
    "C_loose":    dict(df=0.02, dz=0.20, mac=0.90, presence=0.3),
}
ZETA_PHYSICAL = 0.005   # poles below this are usually harmonic / instrumentation lines, not structural modes


# ----------------------------------------------------------------------------- SSI-cov
def output_covariances(records, n_lag, ref):
    """R[k] = E[y(t+k) y_ref(t)^T] for k = 0..n_lag, averaged over records (weighted by usable length)."""
    n = records[0].shape[0]
    r = len(ref)
    R = np.zeros((n_lag + 1, n, r))
    wsum = 0.0
    for Y in records:
        Y = np.asarray(Y, dtype=float)
        T = Y.shape[1]
        if T <= n_lag + 10:
            continue
        Y = Y - Y.mean(axis=1, keepdims=True)
        nfft = next_fast_len(T + n_lag + 1)
        F = rfft(Y, n=nfft, axis=1)
        acc = np.empty((n_lag + 1, n, r))
        for j, b in enumerate(ref):
            cc = irfft(F * np.conj(F[b])[None, :], n=nfft, axis=1)[:, : n_lag + 1]
            acc[:, :, j] = cc.T
        # unbiased-ish normalisation by the number of overlapping samples at each lag
        acc /= (T - np.arange(n_lag + 1))[:, None, None]
        w = float(T)
        R += w * acc
        wsum += w
    if wsum == 0:
        raise RuntimeError("no record long enough for the requested number of lags")
    return R / wsum


def block_toeplitz(R, i):
    """T1 = [[R_i .. R_1], [R_{i+1} .. R_2], ..., [R_{2i-1} .. R_i]]  (n*i, r*i)."""
    n, r = R.shape[1], R.shape[2]
    T1 = np.empty((n * i, r * i))
    for a in range(i):
        for b in range(i):
            T1[a * n:(a + 1) * n, b * r:(b + 1) * r] = R[i + a - b]
    return T1


def poles_from_order(U, s, q, n, fs):
    """Realisation at model order q: A from the shift of the observability matrix, C its first block row."""
    O = U[:, :q] * np.sqrt(s[:q])[None, :]
    A = lstsq(O[:-n], O[n:], lapack_driver="gelsd")[0]
    C = O[:n]
    lam, psi = eig(A)
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = np.log(lam.astype(complex)) * fs
    f = np.abs(mu) / (2 * np.pi)
    zeta = -np.real(mu) / np.maximum(np.abs(mu), 1e-300)
    phi = C @ psi
    return f, zeta, phi


def mac(a, b):
    num = np.abs(np.vdot(a, b)) ** 2
    den = float(np.real(np.vdot(a, a) * np.vdot(b, b)))
    return num / max(den, 1e-300)


def stabilisation(records, cfg):
    """Sweep model orders, keep physical poles, and mark each as stable against the previous order."""
    fs, i, n_ref = cfg["fs"], cfg["i"], cfg["n_ref"]
    n = records[0].shape[0]
    rms = np.mean([np.sqrt((np.asarray(Y, dtype=float) ** 2).mean(axis=1)) for Y in records], axis=0)
    ref = list(np.argsort(rms)[::-1][:min(n_ref, n)])
    log(f"   SSI-cov: n={n}, refs={len(ref)}, i={i} ({i / fs:.2f} s), lags={2 * i}")
    R = output_covariances(records, 2 * i, ref)
    T1 = block_toeplitz(R, i)
    U, s, _ = svd(T1, full_matrices=False)
    log(f"   Toeplitz {T1.shape}, singular values {s[0]:.3e} .. {s[min(len(s), 100) - 1]:.3e}")

    rows = []                      # one dict per accepted pole
    prev = None
    for q in cfg["orders"]:
        if q >= min(T1.shape) or q >= n * (i - 1):
            break
        f, zeta, phi = poles_from_order(U, s, q, n, fs)
        keep = np.isfinite(f) & (f > cfg["f_lo"]) & (f < cfg["f_hi"]) & (zeta > 1e-4) & (zeta < cfg["zeta_max"])
        # conjugate pairs share f and zeta exactly; keep one representative of each
        seen = []
        cur = []
        for j in np.flatnonzero(keep):
            if any(abs(f[j] - f[k]) < 1e-9 and abs(zeta[j] - zeta[k]) < 1e-12 for k in seen):
                continue
            seen.append(j)
            cur.append(dict(order=int(q), f=float(f[j]), zeta=float(zeta[j]), phi=phi[:, j]))
        cur.sort(key=lambda d: d["f"])
        for d in cur:
            for name in RULES:
                d[name] = False
            if prev:
                cand = min(prev, key=lambda p: abs(p["f"] - d["f"]))
                df = abs(cand["f"] - d["f"]) / max(d["f"], 1e-12)
                dz = abs(cand["zeta"] - d["zeta"]) / max(d["zeta"], 1e-12)
                m = mac(cand["phi"], d["phi"])
                d["df"], d["dz"], d["mac"] = float(df), float(dz), float(m)
                for name, rule in RULES.items():
                    d[name] = bool(df < rule["df"] and dz < rule["dz"] and m > rule["mac"])
        rows += cur
        prev = cur
    return rows, list(cfg["orders"]), ref


def cluster(rows, key, rule, n_orders):
    """Group stable poles into physical modes: same frequency within tolerance and MAC above threshold."""
    pts = [d for d in rows if d.get(key)]
    pts.sort(key=lambda d: d["f"])
    groups = []
    for d in pts:
        placed = False
        for g in groups:
            if abs(g["f"] - d["f"]) / max(g["f"], 1e-12) < 2 * rule["df"] and mac(g["phi"], d["phi"]) > rule["mac"]:
                g["members"].append(d)
                g["f"] = float(np.mean([m["f"] for m in g["members"]]))
                placed = True
                break
        if not placed:
            groups.append(dict(f=d["f"], phi=d["phi"], members=[d]))
    out = []
    for g in groups:
        orders = sorted({m["order"] for m in g["members"]})
        pres = len(orders) / max(n_orders, 1)
        if pres < rule["presence"]:
            continue
        out.append(dict(f=float(np.median([m["f"] for m in g["members"]])),
                        f_std=float(np.std([m["f"] for m in g["members"]])),
                        zeta=float(np.median([m["zeta"] for m in g["members"]])),
                        presence=float(pres), n_orders=len(orders),
                        order_min=int(min(orders)), order_max=int(max(orders))))
    out.sort(key=lambda d: d["f"])
    return out


def diagram(rows, modes, case, cfg, path):
    fig, ax = plt.subplots(figsize=(9, 5))
    for d in rows:
        if d.get("A_tight"):
            ax.plot(d["f"], d["order"], "k.", ms=4)
        elif d.get("B_standard"):
            ax.plot(d["f"], d["order"], ".", color="tab:blue", ms=4)
        elif d.get("C_loose"):
            ax.plot(d["f"], d["order"], ".", color="0.6", ms=3)
        else:
            ax.plot(d["f"], d["order"], "+", color="0.85", ms=3)
    for m in modes["B_standard"]:
        ax.axvline(m["f"], color="tab:red", lw=0.8, alpha=0.5)
    ax.set_xlim(cfg["f_lo"], cfg["f_hi"])
    ax.set_xlabel("frequency [Hz]")
    ax.set_ylabel("model order")
    ax.set_title(f"{case} — SSI-cov stabilisation (black = A tight, blue = B standard, grey = C loose, + = unstable); "
                 f"B gives {len(modes['B_standard'])} modes (red lines)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fdd_reference(case):
    """FDD 6/10 dB counts and k_need from the existing reconstruction JSON, for comparison."""
    p = RECONSTRUCTION / f"{case}.json"
    if not p.exists():
        return {}
    d = json.load(open(p))
    out = {}
    for k in ("fdd6", "fdd10", "n_modes_fdd6", "n_modes_fdd10", "rho_max_sig", "rho_max_raw", "k_need", "k_need_sig"):
        if k in d:
            out[k] = d[k]
    return out


def run_case(case, records, struct):
    cfg = CFG[struct]
    log(f"{case}: {len(records)} healthy training records, {records[0].shape[0]} channels")
    rows, orders, ref = stabilisation(records, cfg)
    n_orders = len({d["order"] for d in rows})
    modes = {name: cluster(rows, name, rule, n_orders) for name, rule in RULES.items()}
    counts = {name: len(v) for name, v in modes.items()}
    counts_phys = {name: int(sum(m["zeta"] >= ZETA_PHYSICAL for m in v)) for name, v in modes.items()}
    res = dict(case=case, structure=struct, fs=cfg["fs"], i=cfg["i"], n_ref=len(ref), refs=[int(x) for x in ref],
               band=[cfg["f_lo"], cfg["f_hi"]], orders=[int(o) for o in orders], n_orders_used=n_orders,
               rules={k: dict(v) for k, v in RULES.items()}, zeta_physical=ZETA_PHYSICAL,
               n_modes=counts, n_modes_zeta_ok=counts_phys, modes=modes,
               fdd_reference=fdd_reference(case))
    json.dump(res, open(OUT / f"{case}.json", "w"), indent=1)
    diagram(rows, modes, case, cfg, OUT / f"{case}.png")
    log(f"{case}: modes A/B/C = {counts['A_tight']}/{counts['B_standard']}/{counts['C_loose']} "
        f"(zeta>={ZETA_PHYSICAL}: {counts_phys['A_tight']}/{counts_phys['B_standard']}/{counts_phys['C_loose']}) | "
        f"B: f = {[round(m['f'], 2) for m in modes['B_standard']]}")
    return res


# ----------------------------------------------------------------------------- structures (same records as run_analysis.py)
def run_route345():
    xy, names, recs = loaders.load_route345()
    for fold, tr_state in {"foldA": "baseline_1", "foldB": "baseline_2"}.items():
        for ax in ("y", "z"):
            train = [r["Y"][ax] for r in recs if r["state"] == tr_state]
            run_case(f"route345_{ax}_{fold}", train, "route345")


def run_hbta():
    xyz, names, recs = loaders.load_hbta("z")
    uds = lambda r: r["state"] == "UDS"
    rep01 = lambda r: r["name"].endswith("_01")
    cases = {
        "hbta_z_P1": [r for r in recs if uds(r) and r["shaker"] == "P1" and rep01(r)],
        "hbta_z_allUDS": [r for r in recs if uds(r) and rep01(r)],
    }
    for case, tr in cases.items():
        log(f"{case}: train {[r['name'] for r in tr]}")
        run_case(case, [r["Y"] for r in tr], "hbta")


def run_lumo():
    meta = loaders.lumo_meta()
    keep, dropped, flags = loaders.lumo_screen(meta)
    rng = np.random.default_rng(24)
    healthy = [m for m in keep if m["state"] == "healthy"]
    train_m = list(rng.choice([m for m in healthy if m["month"] in ("2020-08", "2020-09")], 40, replace=False))
    t0 = time.time()
    train = [loaders.load_lumo_block(m["file"]) for m in train_m]
    log(f"LUMO loaded {len(train)} training blocks in {time.time() - t0:.0f}s")
    for ax in ("x", "y"):
        run_case(f"lumo_{ax}", [b[ax] for b in train], "lumo")


def run_bergsoysund():
    # same seed and filter band as run_analysis; the first 30 of the seeded permutation are a subset of its 100 train records
    xyz, sensors, recs = loaders.load_bergsoysund(n_train=30, n_test=0, seed=0, band=(0.02, 4.9), decim=1)
    tr = [r for r in recs if r["split"] == "train"]
    log(f"Bergsoysund: {len(tr)} training records (subset of the 100 used by run_analysis)")
    for ax in ("x", "y", "z"):
        run_case(f"bergsoysund_{ax}", [r["Y"][ax] for r in tr], "bergsoysund")


# ----------------------------------------------------------------------------- summary
def spearman(a, b):
    """Rank correlation with mid-ranks for ties -- these columns are full of repeated small integers,
    so argsort-based ranking would silently break the coefficient."""
    from scipy.stats import spearmanr
    return float(spearmanr(np.asarray(a, float), np.asarray(b, float)).statistic)


# k_need(0.05) and rho_max on the signal spectrum, transcribed from the reconstruction experiments
REFERENCE_COUNTS = {
    "bergsoysund_x":    dict(k_need=10, rho=9,  fdd6=21, fdd10=15),
    "bergsoysund_y":    dict(k_need=6,  rho=7,  fdd6=21, fdd10=11),
    "bergsoysund_z":    dict(k_need=10, rho=8,  fdd6=22, fdd10=17),
    "hbta_z_P1":        dict(k_need=8,  rho=3,  fdd6=5,  fdd10=4),
    "hbta_z_allUDS":    dict(k_need=5,  rho=5,  fdd6=7,  fdd10=4),
    "lumo_x":           dict(k_need=1,  rho=1,  fdd6=3,  fdd10=3),
    "lumo_y":           dict(k_need=1,  rho=1,  fdd6=3,  fdd10=3),
    "route345_y_foldA": dict(k_need=6,  rho=6,  fdd6=6,  fdd10=5),
    "route345_y_foldB": dict(k_need=20, rho=6,  fdd6=5,  fdd10=3),
    "route345_z_foldA": dict(k_need=2,  rho=3,  fdd6=4,  fdd10=2),
    "route345_z_foldB": dict(k_need=3,  rho=3,  fdd6=4,  fdd10=2),
}


def summary():
    rows = []
    for case, ref in REFERENCE_COUNTS.items():
        p = OUT / f"{case}.json"
        if not p.exists():
            log(f"  missing {p.name}, skipped")
            continue
        d = json.load(open(p))
        rows.append(dict(case=case, k_need=ref["k_need"], rho=ref["rho"], fdd6=ref["fdd6"], fdd10=ref["fdd10"],
                         **{f"ssi_{k}": v for k, v in d["n_modes"].items()},
                         **{f"ssiz_{k}": v for k, v in d["n_modes_zeta_ok"].items()},
                         f_ssi=[round(m["f"], 2) for m in d["modes"]["B_standard"]]))
    if not rows:
        log("nothing to summarise")
        return
    k = [r["k_need"] for r in rows]
    preds = {"spectral rank rho_max": "rho", "FDD 6 dB": "fdd6", "FDD 10 dB": "fdd10",
             "SSI-cov A (tight)": "ssi_A_tight", "SSI-cov B (standard)": "ssi_B_standard",
             "SSI-cov C (loose)": "ssi_C_loose", "SSI-cov B, zeta>=0.5%": "ssiz_B_standard"}
    res = dict(n_cases=len(rows), rules={k_: dict(v) for k_, v in RULES.items()},
               spearman={lab: spearman(k, [r[key] for r in rows]) for lab, key in preds.items()},
               frac_rank_within_1=float(np.mean([abs(r["k_need"] - r["rho"]) <= 1 for r in rows])),
               crit_b_modes_ge_2k={lab: float(np.mean([r[key] >= 2 * r["k_need"] for r in rows]))
                                   for lab, key in preds.items() if key != "rho"},
               rows=rows)
    json.dump(res, open(OUT / "summary.json", "w"), indent=1)

    L = ["# SSI-cov mode count vs the FDD peak count in the reconstruction experiments", "",
         f"{len(rows)} cases. `rho_max` and `k_need(0.05)` are the signal-spectrum values of Table 1 of the report.",
         "", "Counting rules (each pole compared with the nearest pole of the previous model order):", ""]
    for name, r_ in RULES.items():
        L.append(f"- **{name}**: df < {r_['df'] * 100:.0f}%, dzeta < {r_['dz'] * 100:.0f}%, "
                 f"MAC > {r_['mac']}, present in >= {r_['presence'] * 100:.0f}% of orders")
    L += [f"- `zeta ok` additionally drops poles with damping below {ZETA_PHYSICAL * 100:.1f}% "
          "(harmonic / instrumentation lines rather than structural modes).", "",
          "| case | k_need | rho_max | FDD 6dB | FDD 10dB | SSI A | SSI B | SSI C | SSI B, zeta ok |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        L.append(f"| {r['case']} | {r['k_need']} | {r['rho']} | {r['fdd6']} | {r['fdd10']} | "
                 f"{r['ssi_A_tight']} | {r['ssi_B_standard']} | {r['ssi_C_loose']} | {r['ssiz_B_standard']} |")
    L += ["", "## Rank correlation with k_need(0.05)", "", "| predictor | Spearman |", "|---|---:|"]
    for lab in preds:
        L.append(f"| {lab} | {res['spearman'][lab]:.2f} |")
    L += ["", f"|k_need - rho_max| <= 1 in {res['frac_rank_within_1'] * 100:.0f}% of cases.", "",
          "## Criterion (b), second leg: 'modes in band >= 2 * k_need'", "",
          "| mode count used | fraction of cases satisfying it |", "|---|---:|"]
    for lab, v in res["crit_b_modes_ge_2k"].items():
        L.append(f"| {lab} | {v * 100:.0f}% |")
    L += ["", "## Identified frequencies (rule B)", ""]
    for r in rows:
        L.append(f"- **{r['case']}**: {r['f_ssi']}")
    (OUT / "summary.md").write_text("\n".join(L), encoding="utf-8")
    log(f"wrote {OUT / 'summary.md'}")
    print("\n".join(L))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.time()
    jobs = {"route345": run_route345, "hbta": run_hbta, "lumo": run_lumo, "bergsoysund": run_bergsoysund}
    if which == "summary":
        summary()
    elif which == "all":
        for name, fn in jobs.items():
            fn()
        summary()
    else:
        jobs[which]()
    log(f"done {which} in {time.time() - t0:.0f}s")
