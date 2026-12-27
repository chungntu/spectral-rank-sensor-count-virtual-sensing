"""Novelty check for C1: does the GLOBAL POD rank predict the sensor budget as well as the per-frequency spectral rank?

The data-driven sparse-sensing line (Manohar, Brunton & Kutz 2018; gappy POD; QDEIM) takes the number of sensors from the
rank r of a truncated POD basis and reconstructs memorylessly (zero lag).  If r predicts k_need as well as rho_max, C1 is
not new.  The claimed difference: with a multi-lag FIR reconstructor what matters is the rank PER FREQUENCY, which is
smaller than the global rank whenever different frequencies carry different spatial shapes.

Per case (same training / first healthy test group as run_analysis.py):
  rho_max, k_beta(0.05), k_need FIR(0.05)      : from results/reconstruction/<case>.json (unchanged)
  r_eps      : POD eigenvalues of the zero-lag covariance C0, noise floor removed like the spectra (median of the lower
               half), counted at eps = 1e-2 of the signal trace -- the exact analogue of rho_max
  r_tau      : smallest r whose POD truncation leaves <= 5 % of the signal energy (static analogue of k_beta)
  r_GD       : Gavish-Donoho optimal hard threshold for unknown noise, n << T (omega = 1.43 on the singular values)
  k_static   : blind k_need(0.05) of the best ZERO-LAG linear reconstructor (greedy sensors on C0), same test records,
               same signal-noise correction as the FIR numbers

GO (fixed before running):
  (i)  every POD-rank variant has |k_need - r| <= 1 in <= 5/11 cases (rho_max: 8/11), AND
  (ii) k_static > k_need FIR in >= 6/11 cases and k_static is within 1 of r_eps more often than of rho_max.
  (i) only -> PARTIAL GO.  (i) fails -> NO-GO: C1 must be re-framed.

Usage:  python pod_rank_vs_spectral_rank.py      -> results/comparisons/pod_rank.{json,md}
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import loaders
from run_analysis import CFG
from ssi_cov_modes import log

ROOT = Path(__file__).resolve().parent.parent
RECONSTRUCTION = ROOT / "results" / "reconstruction"
OUT = ROOT / "results" / "comparisons"
OUT.mkdir(parents=True, exist_ok=True)
EPS, TAU = 1e-2, 0.05
GD_OMEGA = 1.43          # Gavish & Donoho (2014), unknown noise, aspect ratio n/T -> 0


# ----------------------------------------------------------------------------- static (zero-lag) quantities
def cov0(records):
    n = records[0].shape[0]
    C = np.zeros((n, n))
    N = 0
    for Y in records:
        Y = np.asarray(Y, dtype=np.float64)
        C += Y @ Y.T
        N += Y.shape[1]
    return C / N


def pod_ranks(C0):
    mu = np.clip(np.linalg.eigvalsh(C0)[::-1], 0.0, None)
    n = len(mu)
    floor = np.median(mu[n - max(1, n // 2):])
    mu_s = np.clip(mu - floor, 0.0, None)
    r_eps = int((mu_s >= EPS * mu_s.sum()).sum())
    tail = np.concatenate([np.cumsum(mu_s[::-1])[::-1], [0.0]]) / mu_s.sum()      # tail[r] = share beyond the first r
    r_tau = int(np.argmax(tail <= TAU))
    r_gd = int((np.sqrt(mu) > GD_OMEGA * np.median(np.sqrt(mu))).sum())
    return dict(r_eps=r_eps, r_tau=r_tau, r_GD=r_gd, pod_eigs=mu.tolist())


def static_residual(C, A):
    n = C.shape[0]
    O = [i for i in range(n) if i not in A]
    if not A:
        return float(np.trace(C))
    CAA = C[np.ix_(A, A)] + 1e-8 * np.trace(C[np.ix_(A, A)]) / len(A) * np.eye(len(A))
    COA = C[np.ix_(O, A)]
    return float(np.trace(C[np.ix_(O, O)]) - np.trace(COA @ np.linalg.solve(CAA, COA.T)))


def greedy_static(C, kmax):
    A = []
    for _ in range(kmax):
        best = min((j for j in range(C.shape[0]) if j not in A), key=lambda j: static_residual(C, A + [j]))
        A.append(best)
    return A


def static_nmse(C, A, tests):
    """Blind all-channel NMSE (lost-channel error / all-channel energy) per test record, zero-lag Wiener weights from C0."""
    n = C.shape[0]
    O = [i for i in range(n) if i not in A]
    CAA = C[np.ix_(A, A)] + 1e-8 * np.trace(C[np.ix_(A, A)]) / len(A) * np.eye(len(A))
    W = np.linalg.solve(CAA, C[np.ix_(A, O)])                                     # (k, nO)
    out = []
    for Y in tests:
        Y = np.asarray(Y, dtype=np.float64)
        err = Y[O] - W.T @ Y[A]
        out.append(float((err ** 2).sum() / (Y ** 2).sum()))
    return out


def noise_share(floor, lam, n_lost):
    return float(n_lost * np.sum(floor) / np.sum(lam))


# ----------------------------------------------------------------------------- one case
def run_case(case, train, tests):
    d = json.load(open(RECONSTRUCTION / f"{case}.json"))
    g0 = list(d["n_test"].keys())[0]
    n = d["n"]
    k_list = [k for k in CFG[d["case"].split("_")[0]]["k_list"] if k <= n - 1]
    lam, floor = np.array(d["lam"]), np.array(d["floor"])
    eta_n = noise_share(floor, lam, n)
    C0 = cov0(train)
    ranks = pod_ranks(C0)
    A_all = greedy_static(C0, max(k_list))
    med_raw, med_sig = {}, {}
    for k in k_list:
        e = static_nmse(C0, A_all[:k], tests)
        eta_O = noise_share(floor, lam, n - k)
        med_raw[k] = float(np.median(e))
        med_sig[k] = float(np.median([max(v - eta_O, 0.0) / (1.0 - eta_n) for v in e]))
    kneed = lambda med: next((k for k in k_list if med[k] <= TAU), None)
    row = dict(case=case, n=n, group=g0, n_train=len(train), n_test=len(tests),
               k_fir=d["k_need"][f"{g0}|sig|tau={TAU}"], k_fir_raw=d["k_need"][f"{g0}|raw|tau={TAU}"],
               rho_max=d["rho_max"]["sig"]["0.01"], k_beta=d["k_need_beta"][f"sig|tau={TAU}"],
               k_static=kneed(med_sig), k_static_raw=kneed(med_raw),
               static_nmse_sig=med_sig, static_nmse_raw=med_raw, **{k: v for k, v in ranks.items() if k != "pod_eigs"})
    log(f"{case}: k_FIR {row['k_fir']} | rho {row['rho_max']} k_beta {row['k_beta']} | POD r_eps {row['r_eps']} "
        f"r_tau {row['r_tau']} r_GD {row['r_GD']} | k_static {row['k_static']} (raw {row['k_static_raw']})")
    return row


# ----------------------------------------------------------------------------- structures (same splits as run_analysis.py)
def cases():
    xy, names, recs = loaders.load_route345()
    for fold, (tr, te) in {"foldA": ("baseline_1", "baseline_2"), "foldB": ("baseline_2", "baseline_1")}.items():
        for ax in ("y", "z"):
            yield (f"route345_{ax}_{fold}", [r["Y"][ax] for r in recs if r["state"] == tr], [r["Y"][ax] for r in recs if r["state"] == te])
    xyz, names, recs = loaders.load_hbta("z")
    uds = lambda r: r["state"] == "UDS"
    rep = lambda r, s: r["name"].endswith(s)
    yield ("hbta_z_P1", [r["Y"] for r in recs if uds(r) and r["shaker"] == "P1" and rep(r, "_01")],
           [r["Y"] for r in recs if uds(r) and r["shaker"] == "P1" and rep(r, "_02")])
    yield ("hbta_z_allUDS", [r["Y"] for r in recs if uds(r) and rep(r, "_01")], [r["Y"] for r in recs if uds(r) and rep(r, "_02")])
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
    train = [loaders.load_lumo_block(m["file"]) for m in train_m]
    test = [loaders.load_lumo_block(m["file"]) for m in test_m]
    for ax in ("x", "y"):
        yield (f"lumo_{ax}", [b[ax] for b in train], [b[ax] for b in test])
    del train, test
    xyz, sensors, recs = loaders.load_bergsoysund(n_train=100, n_test=50, seed=0, band=CFG["bergsoysund"]["band"], decim=1)
    for ax in ("x", "y", "z"):
        yield (f"bergsoysund_{ax}", [r["Y"][ax] for r in recs if r["split"] == "train"], [r["Y"][ax] for r in recs if r["split"] == "test"])


def main():
    t0 = time.time()
    rows = [run_case(c, tr, te) for c, tr, te in cases()]
    hit = lambda k, r: k is not None and abs(k - r) <= 1
    preds = ["rho_max", "k_beta", "r_eps", "r_tau", "r_GD"]
    hits = {p: int(sum(hit(r["k_fir"], r[p]) for r in rows)) for p in preds}
    valid = [r for r in rows if r["k_static"] is not None and r["k_fir"] is not None]
    static_more = int(sum(r["k_static"] > r["k_fir"] for r in valid))
    static_near_r = int(sum(hit(r["k_static"], r["r_eps"]) for r in valid))
    static_near_rho = int(sum(hit(r["k_static"], r["rho_max"]) for r in valid))
    crit_i = all(hits[p] <= 5 for p in ("r_eps", "r_tau", "r_GD"))
    crit_ii = static_more >= 6 and static_near_r > static_near_rho
    verdict = "GO" if crit_i and crit_ii else ("PARTIAL GO" if crit_i else "NO-GO")
    res = dict(rows=rows, hits_k_fir=hits, n_cases=len(rows), static_more_than_fir=static_more, n_valid_static=len(valid),
               static_near_r_eps=static_near_r, static_near_rho=static_near_rho, crit_i=crit_i, crit_ii=crit_ii, verdict=verdict)
    json.dump(res, open(OUT / "pod_rank.json", "w"), indent=1)
    L = ["# Novelty check for C1 -- global POD rank vs per-frequency spectral rank", "",
         "k_FIR = blind k_need(0.05) of the paper (multi-lag FIR, signal NMSE). k_static = same, best zero-lag reconstructor "
         "(greedy on C0). rho_max, k_beta from the spectra; r_eps / r_tau / r_GD from the POD of the zero-lag covariance.", "",
         "| case | n | **k_FIR** | rho_max | k_beta | r_eps | r_tau | r_GD | **k_static** | k_static raw |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        L.append(f"| {r['case']} | {r['n']} | **{r['k_fir']}** | {r['rho_max']} | {r['k_beta']} | {r['r_eps']} | {r['r_tau']} | {r['r_GD']} | "
                 f"**{r['k_static']}** | {r['k_static_raw']} |")
    L += ["", f"## Hits |k_FIR - predictor| <= 1 ({len(rows)} cases)", "", "| predictor | hits |", "|---|---:|"]
    for p in preds:
        L.append(f"| {p} | {hits[p]}/{len(rows)} |")
    L += ["", f"Zero-lag reconstructor: needs more sensors than the FIR in {static_more}/{len(valid)} cases with both defined; "
          f"k_static within 1 of r_eps in {static_near_r}, of rho_max in {static_near_rho}.", "",
          f"**Verdict (criteria fixed before running): {verdict}** -- (i) every POD variant <= 5/11: {crit_i}; "
          f"(ii) static needs more in >= 6 and tracks r_eps better than rho: {crit_ii}."]
    (OUT / "pod_rank.md").write_text("\n".join(L), encoding="utf-8")
    log(f"{verdict} | done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
