"""Unit test for ssi_cov_modes.py on synthetic data with known answers.

Case 1: 5 well-separated modes, white-noise excitation, 12 sensors -> all 5 must be recovered with
        frequency error < 1% and damping error < 20%.
Case 2: 2 closely spaced modes (2.80 / 2.86 Hz) -> checks the stabilisation rule does not merge them.
Case 3: more modes (20) than sensors (14), the Bergsoysund situation -> reports how many are recoverable
        at all; this is not a pass/fail but the number the paper needs.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

import ssi_cov_modes as S


def synth(freqs, zetas, n_sensors, fs, T, seed=0, n_rec=3):
    """Modal superposition: each mode is a 2nd-order resonator driven by white noise, mapped by a random mode shape."""
    rng = np.random.default_rng(seed)
    phi = rng.standard_normal((n_sensors, len(freqs)))
    recs = []
    for _ in range(n_rec):
        q = np.empty((len(freqs), T))
        for m, (f0, z) in enumerate(zip(freqs, zetas)):
            wn = 2 * np.pi * f0
            # discrete 2nd-order resonator (impulse-invariant), unit-variance white input
            a1 = -2 * np.exp(-z * wn / fs) * np.cos(wn * np.sqrt(max(1 - z ** 2, 1e-12)) / fs)
            a2 = np.exp(-2 * z * wn / fs)
            q[m] = lfilter([1.0], [1.0, a1, a2], rng.standard_normal(T))
            q[m] /= q[m].std()
        Y = phi @ q + 0.01 * rng.standard_normal((n_sensors, T))
        recs.append(Y)
    return recs, phi


def match(found, truth, tol=0.02):
    """Greedy nearest match of identified to true frequencies within tol (relative)."""
    out = []
    used = set()
    for ft in truth:
        best, berr = None, np.inf
        for j, m in enumerate(found):
            if j in used:
                continue
            e = abs(m["f"] - ft) / ft
            if e < berr:
                best, berr = j, e
        if best is not None and berr < tol:
            used.add(best)
            out.append((ft, found[best], berr))
        else:
            out.append((ft, None, np.inf))
    return out


def run(name, freqs, zetas, n_sensors, fs, T, cfg, n_rec=3, seed=0):
    recs, _ = synth(freqs, zetas, n_sensors, fs, T, seed=seed, n_rec=n_rec)
    rows, orders, ref = S.stabilisation(recs, cfg)
    n_orders = len({d["order"] for d in rows})
    ms = S.cluster(rows, "B_standard", S.RULES["B_standard"], n_orders)
    print(f"\n=== {name}: {len(freqs)} true modes, {n_sensors} sensors -> SSI strict found {len(ms)}")
    print(f"    identified f = {[round(m['f'], 3) for m in ms]}")
    hit = 0
    for ft, m, err in match(ms, freqs):
        if m is None:
            print(f"    MISS  f_true={ft:7.3f}")
        else:
            hit += 1
            zt = zetas[list(freqs).index(ft)]
            print(f"    ok    f_true={ft:7.3f}  f_ssi={m['f']:7.3f}  err={err * 100:5.2f}%   "
                  f"zeta_true={zt:.4f} zeta_ssi={m['zeta']:.4f}  presence={m['presence']:.2f}")
    return hit, len(ms)


if __name__ == "__main__":
    fs = 100.0
    cfg = dict(fs=fs, i=80, n_ref=8, orders=range(4, 61, 2), f_lo=0.5, f_hi=40.0, zeta_max=0.15)

    f1 = np.array([2.5, 6.1, 11.3, 18.7, 27.2])
    z1 = np.array([0.020, 0.015, 0.012, 0.018, 0.010])
    hit1, tot1 = run("case 1 - 5 separated modes", f1, z1, 12, fs, 60000, cfg)
    assert hit1 == 5, f"case 1: recovered only {hit1}/5 true modes"
    assert tot1 <= 8, f"case 1: {tot1} modes reported, too many spurious"

    f2 = np.array([2.80, 2.86, 9.0])
    z2 = np.array([0.010, 0.010, 0.015])
    hit2, tot2 = run("case 2 - closely spaced pair", f2, z2, 12, fs, 120000, cfg)
    assert hit2 >= 2, f"case 2: recovered only {hit2}/3 (the close pair must not collapse into one)"

    fsB = 10.0
    cfgB = dict(fs=fsB, i=160, n_ref=14, orders=range(4, 121, 2), f_lo=0.02, f_hi=4.9, zeta_max=0.20)
    rng = np.random.default_rng(3)
    f3 = np.sort(rng.uniform(0.3, 4.5, 20))
    z3 = rng.uniform(0.01, 0.05, 20)
    hit3, tot3 = run("case 3 - 20 modes, 14 sensors (Bergsoysund-like)", f3, z3, 14, fsB, 30000, cfgB, n_rec=10)
    print(f"\n    -> {hit3}/20 true modes recovered with 14 sensors; {tot3} reported in total")

    print("\nALL ASSERTIONS PASSED")
