"""Why does Bergsoysund's y axis show only 9 SSI modes when x and z show 21-22?

The dataset ships a 50-mode modal model (phi: 42 DOF x 50 modes, f_n up to 4.35 Hz) but it is not split
per direction, so 'modes in band' has so far been quoted as a single number for all three axes.  This
script:
  1. resolves the DOF ordering of phi empirically (sensor-major vs axis-major) by which one matches the
     SSI-identified shapes better -- a self-validating check, not an assumption;
  2. computes, for every model mode, how its energy splits over the x / y / z directions, giving a
     per-axis count of modes that are actually observable on that axis;
  3. pairs each SSI-identified mode with its best-MAC model mode and reports the frequency error.

Output: results/modal/berg_mac.json + berg_mac.png, and a printed summary.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import loaders
import ssi_cov_modes as S

OUT = Path(__file__).resolve().parent.parent / "results" / "modal"
AXES = ("x", "y", "z")
PART_THRESHOLD = 0.20   # a mode "lives on" an axis if that axis carries >= 20% of its shape energy


def mac(a, b):
    return float(np.abs(np.vdot(a, b)) ** 2 / max(float(np.real(np.vdot(a, a) * np.vdot(b, b))), 1e-300))


def phi_blocks(phi, sensors, sensor_xyz, pontoon_xyz, order):
    """Project the modal model onto the accelerometer locations.

    The model carries 42 DOF = 7 pontoons x 6 DOF (3 translations + 3 rotations) at the pontoon centres,
    while the 14 accelerometers sit on the deck about 4.5 m either side of each pontoon and 1.2-1.5 m
    above it.  A sensor therefore sees  u_s = t_p + omega_p x (x_s - x_p),  not the pontoon translation
    alone.  Returns {axis: (n_sensors, n_modes)}.
    """
    n_p = pontoon_xyz.shape[0]
    n_m = phi.shape[1]
    out = np.zeros((len(sensors), 3, n_m))
    for i, (name, xs) in enumerate(zip(sensors, sensor_xyz)):
        p = int(str(name)[0]) - 1
        d = xs - pontoon_xyz[p]
        if order == "pontoon_major":          # [p0: tx,ty,tz,rx,ry,rz, p1: ...]
            t = phi[6 * p:6 * p + 3]
            r = phi[6 * p + 3:6 * p + 6]
        else:                                  # dof_major: [tx(all p), ty(all p), ..., rz(all p)]
            t = phi[[0 * n_p + p, 1 * n_p + p, 2 * n_p + p]]
            r = phi[[3 * n_p + p, 4 * n_p + p, 5 * n_p + p]]
        out[i] = t + np.cross(r, d[:, None] * np.ones((1, n_m)), axis=0)
    return {ax: out[:, k, :] for k, ax in enumerate(AXES)}


def main():
    modal = loaders.berg_modal()
    phi, f_n = modal["phi"], modal["f_n"]
    xyz, sensors, recs = loaders.load_bergsoysund(n_train=30, n_test=0, seed=0, band=(0.02, 4.9), decim=1, verbose=False)
    n = len(sensors)
    print(f"sensors ({n}): {sensors}")
    print(f"modal model: phi {phi.shape}, {len(f_n)} modes, f_n {f_n.min():.3f}-{f_n.max():.3f} Hz")

    # ---- SSI per axis (re-run to keep the mode shapes, which the main script does not store)
    cfg = S.CFG["bergsoysund"]
    ssi = {}
    for ax in AXES:
        rows, orders, ref = S.stabilisation([r["Y"][ax] for r in recs], cfg)
        n_orders = len({d["order"] for d in rows})
        # cluster, but keep a representative shape for each cluster
        pts = sorted([d for d in rows if d.get("B_standard")], key=lambda d: d["f"])
        groups = []
        rule = S.RULES["B_standard"]
        for d in pts:
            for g in groups:
                if abs(g["f"] - d["f"]) / max(g["f"], 1e-12) < 2 * rule["df"] and mac(g["phi"], d["phi"]) > rule["mac"]:
                    g["members"].append(d)
                    g["f"] = float(np.mean([m["f"] for m in g["members"]]))
                    break
            else:
                groups.append(dict(f=d["f"], phi=d["phi"], members=[d]))
        keep = [g for g in groups if len({m["order"] for m in g["members"]}) / max(n_orders, 1) >= rule["presence"]]
        ssi[ax] = [dict(f=float(np.median([m["f"] for m in g["members"]])),
                        zeta=float(np.median([m["zeta"] for m in g["members"]])),
                        phi=g["members"][len(g["members"]) // 2]["phi"]) for g in sorted(keep, key=lambda g: g["f"])]
        print(f"  SSI {ax}: {len(ssi[ax])} modes")

    # ---- 1. resolve the DOF ordering by which one pairs better with the SSI shapes
    scores = {}
    for order in ("pontoon_major", "dof_major"):
        B = phi_blocks(phi, sensors, xyz, modal["coords"], order)
        tot = 0.0
        for ax in AXES:
            for m_ in ssi[ax]:
                tot += max(mac(m_["phi"], B[ax][:, j]) for j in range(phi.shape[1]))
        scores[order] = tot / max(sum(len(v) for v in ssi.values()), 1)
    order = max(scores, key=scores.get)
    print(f"\nDOF ordering: mean best MAC  " + "  ".join(f"{k}={v:.3f}" for k, v in scores.items())
          + f"  ->  using {order}")
    B = phi_blocks(phi, sensors, xyz, modal["coords"], order)

    # ---- 2. per-axis energy split of the 50 model modes
    energy = np.array([[np.sum(B[ax][:, j] ** 2) for ax in AXES] for j in range(phi.shape[1])])   # (50, 3)
    frac = energy / np.maximum(energy.sum(axis=1, keepdims=True), 1e-300)
    per_axis_count = {ax: int((frac[:, k] >= PART_THRESHOLD).sum()) for k, ax in enumerate(AXES)}
    dominant = {ax: int((frac.argmax(axis=1) == k).sum()) for k, ax in enumerate(AXES)}
    print(f"\nmodel modes with >= {PART_THRESHOLD:.0%} of their energy on each axis: {per_axis_count}")
    print(f"model modes whose dominant axis is:                                  {dominant}")

    # ---- 3. pair SSI modes with model modes
    pairing = {}
    for ax in AXES:
        rows = []
        for m_ in ssi[ax]:
            macs = np.array([mac(m_["phi"], B[ax][:, j]) for j in range(phi.shape[1])])
            j = int(macs.argmax())
            rows.append(dict(f_ssi=round(m_["f"], 3), zeta=round(m_["zeta"], 4), f_model=round(float(f_n[j]), 3),
                             model_mode=j + 1, mac=round(float(macs[j]), 3),
                             df_pct=round(100 * abs(m_["f"] - f_n[j]) / max(f_n[j], 1e-12), 1),
                             axis_frac=round(float(frac[j, AXES.index(ax)]), 2)))
        pairing[ax] = rows
        good = [r for r in rows if r["mac"] > 0.6]
        print(f"\n--- {ax}: {len(rows)} SSI modes, {len(good)} paired with MAC > 0.6")
        for r in rows:
            flag = "  " if r["mac"] > 0.6 else " ?"
            print(f"{flag} f_ssi={r['f_ssi']:6.3f}  best model #{r['model_mode']:2d} f={r['f_model']:6.3f} "
                  f"(df={r['df_pct']:5.1f}%)  MAC={r['mac']:.3f}  axis share of that mode={r['axis_frac']:.2f}")

    res = dict(dof_order=order, order_scores=scores, sensors=list(sensors),
               part_threshold=PART_THRESHOLD, per_axis_count=per_axis_count, dominant_axis_count=dominant,
               n_ssi={ax: len(ssi[ax]) for ax in AXES},
               n_paired_mac_gt_0p6={ax: int(sum(r["mac"] > 0.6 for r in pairing[ax])) for ax in AXES},
               k_need={"x": 10, "y": 6, "z": 10},
               pairing=pairing,
               model_axis_fraction=[[round(float(v), 3) for v in row] for row in frac],
               model_f=[round(float(v), 4) for v in f_n])
    json.dump(res, open(OUT / "berg_mac.json", "w"), indent=1)

    # ---- figure
    fig, axarr = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    a = axarr[0]
    bottom = np.zeros(len(f_n))
    for k, ax_ in enumerate(AXES):
        a.bar(np.arange(1, len(f_n) + 1), frac[:, k], bottom=bottom, label=ax_, width=0.85)
        bottom += frac[:, k]
    a.set_ylabel("share of shape energy")
    a.set_title(f"Bergsoysund modal model: how each of the {len(f_n)} modes splits over the three axes "
                f"({order}); >= {PART_THRESHOLD:.0%} counts as observable")
    a.legend(ncol=3, fontsize=8)
    a = axarr[1]
    for k, ax_ in enumerate(AXES):
        a.plot(np.arange(1, len(f_n) + 1), f_n, "k-", lw=0.5) if k == 0 else None
    a.plot(np.arange(1, len(f_n) + 1), f_n, "k.", ms=4, label="model f_n")
    for ax_, mark, col in zip(AXES, ("o", "s", "^"), ("tab:blue", "tab:orange", "tab:green")):
        for r in pairing[ax_]:
            a.plot(r["model_mode"], r["f_ssi"], mark, mfc="none", color=col, ms=7,
                   label=f"SSI {ax_}" if r is pairing[ax_][0] else None)
    a.set_xlabel("model mode number")
    a.set_ylabel("frequency [Hz]")
    a.set_yscale("log")
    a.legend(fontsize=8)
    a.set_title("SSI-identified modes placed at their best-MAC model mode")
    fig.tight_layout()
    fig.savefig(OUT / "berg_mac.png", dpi=140)
    plt.close(fig)
    print(f"\nwrote {OUT / 'berg_mac.json'} and berg_mac.png")

    print("\n================ SUMMARY ================")
    print(f"{'axis':5s} {'k_need':>7s} {'SSI modes':>10s} {'paired MAC>0.6':>15s} {'model modes on axis':>21s}")
    for ax in AXES:
        print(f"{ax:5s} {res['k_need'][ax]:7d} {res['n_ssi'][ax]:10d} "
              f"{res['n_paired_mac_gt_0p6'][ax]:15d} {per_axis_count[ax]:21d}")


if __name__ == "__main__":
    main()
