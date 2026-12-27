"""Replication of the recoverability experiment on the Route 345 bridge (Waddington, NY).

30 dual-axis wireless accelerometers on a 5-stringer x 6-station grid (1.96 m spacing,
16.5 m span), 128 Hz, ~90 s truck-crossing records, 8 structural states (2 baselines,
6 damage states).  A14 is excluded (saturated lateral channel, see Study 10).

Splits:
  healthy_split : train baseline_1 (3 records)      -> test baseline_2 (3 records)
  damage_split  : train baseline_1+baseline_2 (6)   -> test all damage states (19 records)
                  (does a healthy-state covariance still predict recoverability after damage?)
Band: 0.5-25 Hz (modes at 3.85, 8.10, 12.50 Hz; MEMS noise floor above).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from recoverability_core import bandpass, build_patterns_generic, count_fig, decision_stats, scatter_fig, score_patterns  # noqa: E402

import os
H5 = Path(os.environ.get("VS8_DATA_ROOT", Path(__file__).resolve().parents[2] / "data")) / "08_Bridge_Route345_Wireless/Rt345Bridge.h5"
OUT = Path(__file__).resolve().parents[1] / "results" / "route345"
FS = 128.0
EXCLUDED = {"A14"}
RNG = np.random.default_rng(345)


def load() -> tuple[np.ndarray, list[str], list[dict]]:
    recs = []
    with h5py.File(H5, "r") as h:
        g0 = h["baseline_1"]["acceleration"]["test_1"]
        names = [n for n in sorted(g0.keys()) if n not in EXCLUDED]
        xy = np.array([g0[n].attrs["position"][:2] for n in names])
        for st in h:
            for t in sorted(h[st]["acceleration"].keys()):
                g = h[st]["acceleration"][t]
                Y = {ax: np.array([np.asarray(g[n][ax]).ravel() for n in names]) for ax in ("y", "z")}
                ok = all(np.all(np.isfinite(Y[ax])) and np.all(Y[ax].std(axis=1) > 1e-9) for ax in Y)
                if not ok:
                    print("skip", st, t, "dead channel")
                    continue
                recs.append(dict(state=st, test=t, Y={ax: bandpass(Y[ax] - Y[ax].mean(axis=1, keepdims=True), FS, 0.5, 25.0) for ax in Y}))
    return xy, names, recs


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    xy, names, recs = load()
    n = len(names)
    print(f"{len(recs)} records, {n} nodes")
    xs, ys = np.unique(xy[:, 0]), np.unique(xy[:, 1])
    stations = [[i for i in range(n) if xy[i, 0] == x] for x in xs]      # 6 lines of <=5 nodes (transverse)
    stringers = [[i for i in range(n) if xy[i, 1] == y] for y in ys]     # 5 lines of 6 nodes (longitudinal)
    patterns = build_patterns_generic(xy, ks=(3, 6, 9, 12, 15), n_random=60, rng=RNG,
                                      lines={"station_line": stations, "stringer_line": stringers})
    print("patterns:", len(patterns), sorted({p["family"] for p in patterns}))
    splits = {
        "healthy_split": ([r for r in recs if r["state"] == "baseline_1"], [r for r in recs if r["state"] == "baseline_2"]),
        "damage_split": ([r for r in recs if r["state"].startswith("baseline")], [r for r in recs if r["state"].startswith("damage")]),
    }
    out = {"nodes": names, "xy": xy.tolist(), "splits": {}, "decision_stats": {}}
    for sname, (tr, te) in splits.items():
        out["splits"][sname] = {}
        out["decision_stats"][sname] = {}
        for ax in ("y", "z"):
            res = score_patterns(xy, [r["Y"][ax] for r in tr], [r["Y"][ax] for r in te], patterns, RNG)
            out["splits"][sname][ax] = res
            out["decision_stats"][sname][ax] = {k: decision_stats(res["patterns"], k, k_ref=9) for k in ("cg_pooled", "cg_scaled", "kriging", "oracle", "cg_modal_adaptive")}
            d = out["decision_stats"][sname][ax]["cg_pooled"]
            print(f"  {sname} {ax}: n_train={res['n_train']} n_test={res['n_test']} L={res['kriging_length']:.1f} m | "
                  f"rho_r={d['spearman_index_all']:.3f} rho_gap={d['spearman_gap_all']:.3f} rho_k={d['spearman_count_all']:.2f} "
                  f"random9={d.get('median_random', float('nan')):.3f} clustered9={d.get('median_clustered', float('nan')):.3f} "
                  f"ratio={d.get('clustered_over_random', float('nan')):.2f}")
            scatter_fig(res["patterns"], ["cg_pooled", "cg_modal_adaptive", "kriging", "oracle"],
                        f"Route 345, {sname}, axis {ax}: NMSE vs a priori index", OUT / f"fig_error_vs_index_{sname}_{ax}.png")
            count_fig(res["patterns"], "cg_pooled", f"Route 345, {sname}, axis {ax}: arrangement vs count", OUT / f"fig_count_vs_arrangement_{sname}_{ax}.png", RNG)
    with open(OUT / "summary.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("done ->", OUT)


if __name__ == "__main__":
    main()
