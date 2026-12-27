"""Global (zero-lag) PCA rank at 90 % and 95 % of the response energy, for the eight cases of the paper.

The global PCA rank is the
number of principal components of the time-domain covariance C0 of the training records needed to carry a given share
of the energy. It is computed both on the raw eigenvalues and after removing the noise floor exactly as for the
spectral rank (median of the lower half of the eigenvalues), and compared with rho_max and with k* (tau = 0.05).

Same training records as run_analysis.py / pod_rank_vs_spectral_rank.py.

    python -X utf8 code/pca_rank_energy.py   -> results/comparisons/pca_rank_energy.{json,md}
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from pod_rank_vs_spectral_rank import cases, cov0

ROOT = Path(__file__).resolve().parent.parent
RECONSTRUCTION = ROOT / "results" / "reconstruction"
OUT = ROOT / "results" / "comparisons"
OUT.mkdir(parents=True, exist_ok=True)
SHORT = {"lumo_x": "LUMO x", "lumo_y": "LUMO y", "bergsoysund_x": "Bergsøysund x", "bergsoysund_y": "Bergsøysund y",
         "bergsoysund_z": "Bergsøysund z", "route345_y_foldA": "Route 345 y", "route345_z_foldA": "Route 345 z",
         "hbta_z_allUDS": "HBTA z, both positions"}
SHARES = (0.90, 0.95)


def n_components(mu, share):
    c = np.cumsum(mu) / mu.sum()
    return int(np.argmax(c >= share - 1e-12) + 1)


def main():
    t0 = time.time()
    rows = {}
    for case, train, _tests in cases():
        if case not in SHORT:
            continue
        mu = np.clip(np.linalg.eigvalsh(cov0(train))[::-1], 0.0, None)
        n = len(mu)
        floor = np.median(mu[n - max(1, n // 2):])
        mu_s = np.clip(mu - floor, 0.0, None)
        d = json.load(open(RECONSTRUCTION / f"{case}.json", encoding="utf-8"))
        g0 = next(g for g in d["rows"][0]["groups"] if g.startswith("healthy"))
        rec = dict(label=SHORT[case], n=n, rho_max=d["rho_max"]["sig"]["0.01"],
                   k_star=d["k_need"][f"{g0}|sig|tau=0.05"], eigs=mu.tolist(), floor=float(floor))
        for s in SHARES:
            rec[f"pca_raw_{int(s * 100)}"] = n_components(mu, s)
            rec[f"pca_sig_{int(s * 100)}"] = n_components(mu_s, s)
        rows[case] = rec
        print(f"{case}: k* {rec['k_star']} rho {rec['rho_max']} | PCA sig 90/95 {rec['pca_sig_90']}/{rec['pca_sig_95']}"
              f" raw 90/95 {rec['pca_raw_90']}/{rec['pca_raw_95']}", flush=True)
    order = [c for c in SHORT if c in rows]
    preds = ["rho_max", "pca_sig_90", "pca_sig_95", "pca_raw_90", "pca_raw_95"]
    hits = {p: sum(abs(rows[c]["k_star"] - rows[c][p]) <= 1 for c in order) for p in preds}
    mae = {p: float(np.mean([abs(rows[c]["k_star"] - rows[c][p]) for c in order])) for p in preds}
    json.dump(dict(rows=rows, hits=hits, mae=mae), open(OUT / "pca_rank_energy.json", "w", encoding="utf-8"), indent=1,
              ensure_ascii=False)
    L = ["# Global PCA rank at 90 % and 95 % energy vs spectral rank", "",
         "k* = smallest tested network meeting the 5 % pooled noise-adjusted NMSE (multi-lag FIR). "
         "PCA = principal components of the zero-lag covariance of the training records; 'sig' after removing the noise "
         "floor as for the spectral rank, 'raw' without.", "",
         "| case | n | k* | ρ_max | PCA 90 % (sig) | PCA 95 % (sig) | PCA 90 % (raw) | PCA 95 % (raw) |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c in order:
        r = rows[c]
        L.append(f"| {r['label']} | {r['n']} | {r['k_star']} | {r['rho_max']} | {r['pca_sig_90']} | {r['pca_sig_95']} | "
                 f"{r['pca_raw_90']} | {r['pca_raw_95']} |")
    L += ["", "| predictor | within one sensor of k* | mean absolute difference |", "|---|---:|---:|"]
    for p in preds:
        L.append(f"| {p} | {hits[p]}/{len(order)} | {mae[p]:.2f} |")
    (OUT / "pca_rank_energy.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
