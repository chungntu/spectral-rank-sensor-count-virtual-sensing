"""checks on the spectral-rank estimator, on the exact training sets of
the paper (run_analysis's selection is reused by replacing its analyse() step).

For every case:
  * effective number of Welch averages (segments, Hann window, 50 % overlap);
  * rho_max at the paper's resolution and at half and double the segment length (Delta f x2 and x0.5);
  * a robust alternative to the maximum over energetic bins: the 95th percentile of rho over those bins;
  * rho_max at epsilon 1e-2 / 1e-3 and energetic share 0.80 / 0.90 / 0.95;
  * the HBTA training records (shaker position, excitation, direction) from run_analysis's log line.

    python rank_sensitivity.py lumo|route345|bergsoysund|hbta   -> results/rank_sensitivity/rank_checks_<structure>.json
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_analysis  # noqa: E402
from spectral_fir import energy_mask, noise_floor, signal_spectrum, spectral_eigs_vecs, spectral_rank, welch_csd  # noqa: E402

OUT = HERE.parent / "results" / "rank_sensitivity"
RESULT, LOGS = {}, []


def ranks(train, fs, nperseg, band, eps=1e-2, frac=0.90):
    f, S, nseg = welch_csd(train, fs, nperseg, band)
    lam, V = spectral_eigs_vecs(S)
    floor = noise_floor(lam)
    _, lam_s = signal_spectrum(lam, V, floor)
    mask = energy_mask(lam_s, frac)
    rho = spectral_rank(lam_s, eps)[mask]
    return dict(nseg=int(nseg), df=float(f[1] - f[0]), rho_max=int(rho.max()), rho_p95=float(np.percentile(rho, 95)),
                rho_median=float(np.median(rho)), n_bins=int(mask.sum()))


def analyse(case, names, train, tests, cfg, test_meta=None, extra=None):
    fs, band, nps = cfg["fs"], cfg["band"], cfg["nperseg"]
    n = train[0].shape[0]
    rec = dict(case=case, n=n, n_train=len(train), samples_per_record=[int(x.shape[1]) for x in train][:5], fs=fs, nperseg=nps,
               window="hann", overlap=0.5)
    rec["resolution"] = {str(m): ranks(train, fs, int(nps * m), band) for m in (0.5, 1.0, 2.0)}
    rec["conventions"] = {f"eps={eps}|frac={frac}": ranks(train, fs, nps, band, eps, frac)["rho_max"]
                          for eps in (1e-2, 1e-3) for frac in (0.80, 0.90, 0.95)}
    rec["log_tail"] = LOGS[-3:]
    RESULT[case] = rec
    r1 = rec["resolution"]["1.0"]
    print(f"[{case}] n={n} train={len(train)} segments={r1['nseg']} df={r1['df']:.4g} | rho_max at x0.5/x1/x2 segment: "
          + " / ".join(str(rec["resolution"][m]["rho_max"]) for m in ("0.5", "1.0", "2.0"))
          + f" | p95={r1['rho_p95']:.1f} | conventions {rec['conventions']}", flush=True)


def log(msg):
    LOGS.append(str(msg))
    print(msg, flush=True)


if __name__ == "__main__":
    which = sys.argv[1]
    run_analysis.analyse = analyse
    run_analysis.log = log
    {"route345": run_analysis.run_route345, "hbta": run_analysis.run_hbta, "lumo": run_analysis.run_lumo,
     "bergsoysund": run_analysis.run_bergsoysund}[which]()
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(dict(cases=RESULT, log=LOGS), open(OUT / f"rank_checks_{which}.json", "w", encoding="utf-8"), indent=1)
    print("wrote", OUT / f"rank_checks_{which}.json")
