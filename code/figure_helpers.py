"""Shared plotting defaults and readers for reconstruction and modal results."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter

import loaders
from scipy.signal import welch

OUT = Path(__file__).resolve().parent.parent / "results" / "modal"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8985"
SURFACE = "#ffffff"
RANK_SELECTED = "#165a9e"
RECONSTRUCTION = OUT.parent / "reconstruction"
_CACHE = {}


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 10,
        "axes.labelsize": 10, "axes.titlesize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.fontsize": 9, "legend.frameon": False,
        "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "lines.linewidth": 1.4, "lines.markersize": 5,
        "grid.color": "#e8e8e6", "grid.linewidth": 0.6,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def _case(case):
    if case not in _CACHE:
        _CACHE[case] = json.load(open(RECONSTRUCTION / f"{case}.json"))
    return _CACHE[case]


def _poles(case):
    """All poles of the SSI-cov stabilisation diagram for one case, on the same records as ssi_cov_modes.py.  Cached to
    results/modal/poles_<case>.json because the run takes minutes and the case JSON keeps only the clustered modes."""
    cache = OUT / f"poles_{case}.json"
    if cache.exists():
        return json.load(open(cache))
    from ssi_cov_modes import CFG as SSI_CFG, RULES, cluster, stabilisation
    st = case.split("_")[0]
    if st == "bergsoysund":
        _, _, recs = loaders.load_bergsoysund(n_train=30, n_test=0, seed=0, band=(0.02, 4.9), decim=1, verbose=False)
        records = [r["Y"][case.split("_")[1]] for r in recs]
    elif st == "route345":
        _, _, recs = loaders.load_route345()
        ax, fold = case.split("_")[1], case.split("_")[2]
        state = {"foldA": "baseline_1", "foldB": "baseline_2"}[fold]
        records = [r["Y"][ax] for r in recs if r["state"] == state]
    else:
        meta = loaders.lumo_meta()
        keep, _, _ = loaders.lumo_screen(meta)
        rng = np.random.default_rng(24)
        healthy = [m for m in keep if m["state"] == "healthy"]
        train_m = list(rng.choice([m for m in healthy if m["month"] in ("2020-08", "2020-09")], 40, replace=False))
        records = [loaders.load_lumo_block(m["file"])[case.split("_")[1]] for m in train_m]
    rows, _, _ = stabilisation(records, SSI_CFG[st])
    n_orders = len({d["order"] for d in rows})
    modes = {name: cluster(rows, name, rule, n_orders) for name, rule in RULES.items()}
    out = dict(case=case, band=[SSI_CFG[st]["f_lo"], SSI_CFG[st]["f_hi"]],
               poles=[dict(order=d["order"], f=d["f"], A=d["A_tight"], B=d["B_standard"], C=d["C_loose"]) for d in rows],
               modes={k: [m["f"] for m in v] for k, v in modes.items()})
    json.dump(out, open(cache, "w"))
    return out
