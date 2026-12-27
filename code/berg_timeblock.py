"""Bergsøysund with a time-blocked split instead of the random split.

The paper's split (loaders.load_bergsoysund, seed 0) draws 150 qualifying records at random from 2014–2018, so a
training and a test record can come from the same storm. Here the qualifying records (all 14 tri-axial sensors,
>= 18000 samples) are ordered in time; the 100 EARLIEST train and the 50 LATEST test, so training and test periods
do not overlap. Everything else (band, Welch, k grid, greedy, FIR window by leave-one-record-out) is run_analysis's.

    python berg_timeblock.py   -> results/reconstruction/bergsoysund_<axis>_timeblock.json (+ .png)
"""
import sys
import time
import warnings
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import loaders  # noqa: E402
import run_analysis  # noqa: E402
from recoverability_core import bandpass  # noqa: E402


def load_timeblock(n_train=100, n_test=50, band=(0.02, 4.9), min_samples=18000, fs=10.0):
    inv = loaders.berg_inventory(); names = np.array(inv["names"]); n_ok = np.array(inv["n_ok"])
    cand = np.flatnonzero(n_ok == 42)
    cand = cand[np.argsort(names[cand])]                        # names carry the timestamp: chronological order
    recs, sensors = [], None
    with h5py.File(loaders.BERG_H5, "r") as f:
        def ok(i):
            return f[names[i]]["acceleration"]["4N"]["z"].shape[0] >= min_samples
        early = []
        for i in cand:
            if ok(i):
                early.append(i)
            if len(early) >= n_train:
                break
        late = []
        for i in cand[::-1]:
            if ok(i) and i not in early:
                late.append(i)
            if len(late) >= n_test:
                break
        late = late[::-1]
        print(f"train {names[early[0]]} .. {names[early[-1]]}; test {names[late[0]]} .. {names[late[-1]]}", flush=True)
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
                    Y = bandpass(Y.reshape(-1, T), fs, band[0], band[1]).reshape(len(sensors), 3, T)
                recs.append(dict(name=names[i], split=split, Y={ax: Y[:, k, :].astype(np.float32) for k, ax in enumerate(("x", "y", "z"))}))
    return sensors, recs


if __name__ == "__main__":
    t0 = time.time()
    cfg = run_analysis.CFG["bergsoysund"]
    sensors, recs = load_timeblock(band=cfg["band"])
    tr = [r for r in recs if r["split"] == "train"]; te = [r for r in recs if r["split"] == "test"]
    run_analysis.log(f"Bergsoysund time-blocked: {len(tr)} train, {len(te)} test records ({time.time() - t0:.0f}s)")
    axes = sys.argv[1:] or ["x", "y", "z"]
    for ax in axes:
        run_analysis.analyse(f"bergsoysund_{ax}_timeblock", sensors, [r["Y"][ax] for r in tr], {"healthy_heldout": [r["Y"][ax] for r in te]}, cfg,
                          test_meta={"healthy_heldout": [dict(name=r["name"]) for r in te]})
    run_analysis.log(f"done in {time.time() - t0:.0f}s")
