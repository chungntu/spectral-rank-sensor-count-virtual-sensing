"""Dataset loaders for the four structures.

Each loader returns records as dicts with a per-axis array Y (n_nodes, n_samples), zero-mean, band-passed.
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
import time
import warnings
from pathlib import Path

import h5py
import numpy as np
from scipy.signal import decimate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(HERE / "shared"))
from recoverability_core import bandpass  # noqa: E402

_E = Path(os.environ.get("VS8_DATA_ROOT", ROOT / "data"))
LUMO_BLOCKS = _E / "13_Tower_LUMO_Lattice_24m" / "DATA" / "blocks_200hz"
ROUTE345_H5 = _E / "08_Bridge_Route345_Wireless" / "Rt345Bridge.h5"
HBTA_H5 = _E / "05_Bridge_Hell_Railway_Truss" / "DATA" / "data_100Hz.h5"
BERG_H5 = _E / "02_Bridge_Bergsoysund_Floating" / "data" / "data_10Hz.h5"
BERG_MODAL = _E / "02_Bridge_Bergsoysund_Floating" / "data" / "modal_model_bergsoysund.npz"
G = 9.80665


# ----------------------------------------------------------------------------- Route 345
def load_route345():
    """xy (29,2), names, recs[state,test,Y{y,z}] at 128 Hz, band 0.5-25 Hz (A14 excluded)."""
    import run_route345
    run_route345.H5 = ROUTE345_H5
    return run_route345.load()


# ----------------------------------------------------------------------------- HBTA
def load_hbta(axis="z"):
    """xyz, names, recs[name,shaker,state,mode,direction,Y] at 100 Hz, band 0.5-40 Hz."""
    import run_hbta
    run_hbta.H5 = HBTA_H5
    return run_hbta.load(axis)


def hbta_shaker_force(rec_name, axis=None):
    """Shaker acceleration channel AS, recorded along the excitation direction (y for Y sweeps, z for Z sweeps / noise)."""
    with h5py.File(HBTA_H5, "r") as h:
        g = h[rec_name]["acceleration"]["AS"]
        ax = axis if (axis is not None and axis in g) else sorted(g.keys())[0]
        return np.asarray(g[ax]).ravel()


# ----------------------------------------------------------------------------- LUMO
def lumo_meta():
    files = sorted(glob.glob(str(LUMO_BLOCKS / "*.npz")))
    meta = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        meta.append(dict(file=f, name=str(d["name"]), state=str(d["state"]), dam=str(d["dam_level"]), sev=int(d["n_severed"]),
                         month=str(d["start"])[:7], temp=float(d["temp_mean"])))
    return meta


def lumo_screen(meta, survey_path=RESULTS / "lumo_channel_survey.json", rms_lo=0.25, rms_hi=4.0, kurt_max=50.0):
    """Drop blocks with a faulty channel: NaN, within-block relative RMS far from the channel's yearly profile (dead/noisy), or spiky (kurtosis).
    Uses the channel survey written by code/lumo_channel_survey.py.  Returns (kept_meta, dropped_names, per-channel flag counts)."""
    rows = {r["name"]: r for r in json.load(open(survey_path))}
    R = np.array([rows[m["name"]]["rms"] for m in meta])
    rel = R / np.median(R, axis=1, keepdims=True)            # channel RMS relative to the block's median channel (removes excitation level)
    ratio = rel / np.median(rel, axis=0, keepdims=True)      # ... relative to the yearly median profile of that channel
    K = np.array([rows[m["name"]]["kurt"] for m in meta]); N = np.array([rows[m["name"]]["nan"] for m in meta])
    bad = (ratio < rms_lo) | (ratio > rms_hi) | (K > kurt_max) | N
    keep = [m for m, b in zip(meta, bad) if not b.any()]
    dropped = [m["name"] for m, b in zip(meta, bad) if b.any()]
    return keep, dropped, bad.sum(axis=0).tolist()


def load_lumo_block(f):
    """dict(name,state,dam,sev,temp,month,x,y): 9 x T at 51.6 Hz, band 0.5-20 Hz."""
    import run_lumo
    run_lumo.DATA = LUMO_BLOCKS
    return run_lumo.load_block(f)


LUMO_Z = np.array([8.95, 8.00, 7.00, 5.95, 5.00, 4.00, 2.95, 2.00, 1.00])


# ----------------------------------------------------------------------------- Bergsoysund
def _parse_position(attr):
    """position attrs are strings like '[[-217.8  -13.9  -7. ]]', sometimes with embedded null bytes."""
    s = attr.decode(errors="ignore") if isinstance(attr, bytes) else str(attr)
    s = s.replace(chr(0), "")
    vals = re.findall(r"[-+]?[0-9]*[.]?[0-9]+(?:[eE][-+]?[0-9]+)?", s)
    return np.array([float(v) for v in vals[:3]])

def berg_inventory():
    inv = json.load(open(RESULTS / "bergsoysund_inventory.json"))
    return inv


def load_bergsoysund(n_train=100, n_test=50, seed=0, band=(0.02, 4.9), min_samples=18000, fs=10.0, decim=1, verbose=True):
    """Records with all 14 tri-axial accelerometers (1N..7S) and >= min_samples samples.
    Train/test drawn at random (seeded) from disjoint records.  Y per axis: (14, T) in m/s^2, zero-mean, band-passed;
    optional integer decimation (zero-phase) after filtering.  Also returns pontoon coordinates and per-record covariates
    (mean wind speed over anemometers, mean significant wave proxy) from the file's .global_stats."""
    inv = berg_inventory(); names = np.array(inv["names"]); n_ok = np.array(inv["n_ok"])
    rng = np.random.default_rng(seed)
    cand = np.flatnonzero(n_ok == 42)
    t0 = time.time(); recs = []; xyz = None; sensors = None
    with h5py.File(BERG_H5, "r") as f:
        gs = f[".global_stats"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            U = np.nanmean(np.array([gs["mean"]["wind"][a]["U"][:] for a in sorted(gs["mean"]["wind"].keys())]), axis=0)
            Hs = np.nanmean(np.array([gs["std"]["wave"][w]["h"][:] for w in sorted(gs["std"]["wave"].keys())]), axis=0)
        # pre-filter by length using one channel's shape (cheap: metadata only)
        good = []
        for i in rng.permutation(cand):
            if f[names[i]]["acceleration"]["4N"]["z"].shape[0] >= min_samples:
                good.append(i)
            if len(good) >= n_train + n_test:
                break
        for j, i in enumerate(good):
            g = f[names[i]]["acceleration"]
            if sensors is None:
                sensors = sorted(g.keys())
                xyz = np.array([_parse_position(g[s].attrs["position"]) for s in sensors])
            Y = np.array([[g[s][ax][:] for ax in ("x", "y", "z")] for s in sensors], dtype=float) * G   # (14,3,T)
            T = Y.shape[2]
            Y = Y - Y.mean(axis=2, keepdims=True)
            Y = bandpass(Y.reshape(-1, T), fs, band[0], band[1]).reshape(len(sensors), 3, T)
            if decim > 1:
                Y = decimate(Y, decim, axis=2, zero_phase=True)
            recs.append(dict(name=names[i], split="train" if j < n_train else "test", wind_U=float(U[i]), wave_h=float(Hs[i]),
                             Y={ax: Y[:, k, :].astype(np.float32) for k, ax in enumerate(("x", "y", "z"))}))
            if verbose and (j + 1) % 25 == 0:
                print(f"  bergsoysund: {j + 1}/{len(good)} records loaded ({time.time() - t0:.0f}s)", flush=True)
    return xyz, sensors, recs


def berg_modal():
    m = np.load(BERG_MODAL)
    return dict(omega_n=m["omega_n"], f_n=m["omega_n"] / (2 * np.pi), phi=m["phi"], coords=m["coordinates"])
