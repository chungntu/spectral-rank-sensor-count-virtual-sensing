"""Fourth structure: LUMO lattice tower (9 m, Hannover), 9 measurement levels x 2 axes, 206 Hz,
10-minute blocks over a full year (-12.6 .. +46.1 degC), real reversible damage DAM3/DAM4/DAM6
at two severities (1 and 3 struts).  Question added by this structure: does the a priori index
(estimated from summer healthy blocks) keep predicting recoverability across seasons and after
real damage?

Per axis: 9 nodes with 1-D geometry (height z).  Training: 40 healthy blocks from Aug-Sep 2020.
Test groups: healthy blocks per month (10 each, 12 months) and damaged blocks (15 per
DAM x severity).  Estimators: zero-lag CG (r0) and FIR L=8 at 51.6 Hz (r_lag).
Band 0.5-20 Hz, decimation x4.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, decimate, sosfiltfilt
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fir_index import fir_from_cov, lagged, lagged_cov  # noqa: E402
from recoverability_core import build_patterns_generic, cond_gauss, recoverability_index, shrink_cov  # noqa: E402

import os
DATA = Path(os.environ.get("VS8_DATA_ROOT", Path(__file__).resolve().parents[2] / "data")) / "13_Tower_LUMO_Lattice_24m/DATA/blocks_200hz"
OUT = Path(__file__).resolve().parents[1] / "results" / "lumo_k2to6"
Z = np.array([8.95, 8.00, 7.00, 5.95, 5.00, 4.00, 2.95, 2.00, 1.00])
L = 8
RNG = np.random.default_rng(24)


def load_block(f):
    d = np.load(f, allow_pickle=True)
    fs = float(d["fs"]); acc = np.asarray(d["accel"], dtype=float).T          # 18 x T, g
    acc = acc - acc.mean(axis=1, keepdims=True)
    acc = sosfiltfilt(butter(4, (0.5, 20.0), btype="bandpass", fs=fs, output="sos"), acc, axis=1)
    acc = decimate(acc, 4, axis=1, zero_phase=True)
    return dict(name=str(d["name"]), state=str(d["state"]), dam=str(d["dam_level"]), sev=int(d["n_severed"]), temp=float(d["temp_mean"]),
                month=str(d["start"])[:7], x=acc[0::2].astype(np.float32), y=acc[1::2].astype(np.float32))


def nmse(yo, pred):
    return float(np.sum((yo - pred) ** 2) / np.sum(yo ** 2))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(str(DATA / "*.npz")))
    meta = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        meta.append((f, str(d["state"]), str(d["dam_level"]), int(d["n_severed"]), str(d["start"])[:7], float(d["temp_mean"])))
    healthy = [m for m in meta if m[1] == "healthy"]
    train_files = RNG.choice([m[0] for m in healthy if m[4] in ("2020-08", "2020-09")], 40, replace=False)
    test_groups = {}
    for month in sorted({m[4] for m in healthy}):
        cand = [m[0] for m in healthy if m[4] == month and m[0] not in set(train_files)]
        test_groups[f"healthy_{month}"] = list(RNG.choice(cand, min(10, len(cand)), replace=False))
    for dam in ("DAM3", "DAM4", "DAM6"):
        for sev in (1, 3):
            cand = [m[0] for m in meta if m[2] == dam and m[3] == sev]
            test_groups[f"{dam}_sev{sev}"] = list(RNG.choice(cand, min(15, len(cand)), replace=False))
    print("loading", len(train_files), "training +", sum(len(v) for v in test_groups.values()), "test blocks ...", flush=True)
    train = [load_block(f) for f in train_files]
    tests = {g: [load_block(f) for f in fs] for g, fs in test_groups.items()}
    xy = Z[:, None]
    pats = build_patterns_generic(xy, ks=(2, 3, 4, 5, 6), n_random=30, rng=RNG)
    print("patterns", len(pats), sorted({p["family"] for p in pats}), flush=True)
    out = {"groups": {g: dict(n=len(v), temp_mean=float(np.mean([b["temp"] for b in v]))) for g, v in tests.items()}, "axes": {}}
    for ax in ("x", "y"):
        Ytr = [b[ax] for b in train]
        C = lagged_cov(Ytr, L); S0 = shrink_cov(C[2 * L])
        n = 9
        per_pattern = []
        for p in pats:
            O = np.array(p["lost"]); A = np.array([i for i in range(n) if i not in p["lost"]])
            W0 = cond_gauss(S0, O, A); W, r_lag = fir_from_cov(C, L, A, O)
            row = dict(family=p["family"], k=p["k"], lost=p["lost"], r0=recoverability_index(S0, O, A), r_lag=r_lag, groups={})
            for g, blocks in tests.items():
                e0 = [nmse(b[ax][O], W0 @ b[ax][A]) for b in blocks]
                ef = [nmse(b[ax][O][:, L: b[ax].shape[1] - L].T, lagged(b[ax][A], L) @ W) for b in blocks]
                row["groups"][g] = dict(zero_lag=float(np.median(e0)), fir=float(np.median(ef)))
            per_pattern.append(row)
        # group-level statistics
        gstats = {}
        for g in tests:
            e0 = np.array([r["groups"][g]["zero_lag"] for r in per_pattern]); ef = np.array([r["groups"][g]["fir"] for r in per_pattern])
            r0 = np.array([r["r0"] for r in per_pattern]); rl = np.array([r["r_lag"] for r in per_pattern])
            gstats[g] = dict(spearman_r0_zero_lag=float(spearmanr(r0, e0).statistic), spearman_rlag_fir=float(spearmanr(rl, ef).statistic),
                             median_zero_lag=float(np.median(e0)), median_fir=float(np.median(ef)), median_ratio_fir_over_rlag=float(np.median(ef / np.maximum(rl, 1e-6))),
                             temp=out["groups"][g]["temp_mean"])
        out["axes"][ax] = dict(patterns=per_pattern, group_stats=gstats, median_r0=float(np.median([r["r0"] for r in per_pattern])), median_rlag=float(np.median([r["r_lag"] for r in per_pattern])))
        print(f"== axis {ax}: median r0={out['axes'][ax]['median_r0']:.3f} r_lag={out['axes'][ax]['median_rlag']:.4f}")
        for g, s in gstats.items():
            print(f"   {g:16s} T={s['temp']:6.1f}C  rho(r0,zero-lag)={s['spearman_r0_zero_lag']:.3f}  rho(r_lag,FIR)={s['spearman_rlag_fir']:.3f}  NMSE zero-lag={s['median_zero_lag']:.4f}  FIR={s['median_fir']:.4f}  FIR/r_lag={s['median_ratio_fir_over_rlag']:.2f}", flush=True)
    json.dump(out, open(OUT / "summary.json", "w"), indent=1)
    print("done ->", OUT)


if __name__ == "__main__":
    main()
