"""Extract omitted-channel metrics, worst channels, Bergsoysund exact
predicted-k errors, HBTA 53 omitted channels, time-blocked curves, alternative placements,
and SSI-cov comparison from saved result JSONs (read-only).

Outputs are written ONLY inside results/robustness/.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
RESULTS = ROOT / "results"
OUT = ROOT / "results" / "robustness"
OUT.mkdir(parents=True, exist_ok=True)

TAU = 0.05
CASES = [
    ("lumo_x", "LUMO x"),
    ("lumo_y", "LUMO y"),
    ("bergsoysund_x", "Bergsoysund x"),
    ("bergsoysund_y", "Bergsoysund y"),
    ("bergsoysund_z", "Bergsoysund z"),
    ("route345_y_foldA", "Route 345 y"),
    ("route345_z_foldA", "Route 345 z"),
    ("hbta_z_allUDS", "HBTA z, both positions"),
]


def load_case(case: str) -> dict:
    full = RESULTS / "berg_full_grid" / f"{case}.json"
    path = full if full.exists() else RESULTS / "reconstruction" / f"{case}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def rows_for(d: dict, method: str):
    rows = sorted((r for r in d["rows"] if r["method"] == method), key=lambda r: r["k"])
    g0 = next(g for g in rows[0]["groups"] if g.startswith("healthy"))
    return rows, g0


def first_k(ks, vals, tau=TAU):
    return next((k for k, v in zip(ks, vals) if v is not None and v <= tau), None)


def summarize_row(d: dict, r: dict, g0: str) -> dict:
    g = r["groups"][g0]
    pc_raw = g.get("per_channel") or {}
    names = d["names"]
    # keys in per_channel are stringified channel indices
    pc_named = {names[int(idx)]: float(val) for idx, val in pc_raw.items()}
    vals = np.array(list(pc_named.values()), dtype=float)
    worst_ch = max(pc_named, key=pc_named.get) if pc_named else None
    # Omitted-channel noise-adjusted NMSE (consistent with Eq. 7-8 using omitted-channel energy denominator):
    # Note: raw nmse_lost = sum_{o in O} ||e_o||^2 / sum_{o in O} ||y_o||^2
    # Approximate omitted-channel noise share eta_lost = eta_O / (1 - share_retained), or simply report raw nmse_lost + per-channel stats.
    return dict(
        k=int(r["k"]),
        n_total=int(d["n"]),
        n_omitted=int(d["n"] - r["k"]),
        nmse_sig=float(g["nmse_sig"]),
        nmse_all=float(g["nmse_all"]),
        nmse_lost=float(g["nmse_lost"]),
        pc_median=float(np.median(vals)) if len(vals) else 0.0,
        pc_p90=float(np.percentile(vals, 90)) if len(vals) else 0.0,
        pc_max=float(np.max(vals)) if len(vals) else 0.0,
        pc_min=float(np.min(vals)) if len(vals) else 0.0,
        worst_channel=worst_ch,
        n_above_05=int(np.sum(vals > 0.05)) if len(vals) else 0,
        n_above_10=int(np.sum(vals > 0.10)) if len(vals) else 0,
        n_above_20=int(np.sum(vals > 0.20)) if len(vals) else 0,
        eta_O=float(r["eta_O"]),
    )


def main():
    summary = {"omitted_at_kstar": [], "omitted_at_rho": [], "alt_placements": [], "berg_exact": {}, "hbta_k5_channels": [], "berg_timeblock": {}, "ssi_comparison": {}}

    print("=== 1. OMITTED-CHANNEL & WORST-CHANNEL ERRORS AT k* AND rho_max ===")
    for case, label in CASES:
        d = load_case(case)
        rows, g0 = rows_for(d, "greedy")
        ks = [r["k"] for r in rows]
        rho = int(d["rho_max"]["sig"]["0.01"])
        k_sig = first_k(ks, [r["groups"][g0]["nmse_sig"] for r in rows])
        k_raw = first_k(ks, [r["groups"][g0]["nmse_all"] for r in rows])
        k_lost = first_k(ks, [r["groups"][g0]["nmse_lost"] for r in rows])
        k_pcmax10 = first_k(ks, [r["groups"][g0]["per_channel_max"] for r in rows], tau=0.10)
        k_pcmax20 = first_k(ks, [r["groups"][g0]["per_channel_max"] for r in rows], tau=0.20)

        r_kstar = next(r for r in rows if r["k"] == k_sig)
        s_kstar = summarize_row(d, r_kstar, g0)
        s_kstar.update(case=case, label=label, rho_max=rho, k_sig=k_sig, k_raw=k_raw, k_lost_raw=k_lost, k_pcmax10=k_pcmax10, k_pcmax20=k_pcmax20)
        summary["omitted_at_kstar"].append(s_kstar)

        r_rho = next((r for r in rows if r["k"] == rho), None)
        if r_rho is not None:
            s_rho = summarize_row(d, r_rho, g0)
            s_rho.update(case=case, label=label, rho_max=rho, k_sig=k_sig)
            summary["omitted_at_rho"].append(s_rho)

        print(
            f"{label:24s} | rho={rho:2d} k*={k_sig:2d} (k_O={str(k_lost):>4s}) | "
            f"at k*: NMSE_s={100*s_kstar['nmse_sig']:5.2f}% raw={100*s_kstar['nmse_all']:5.2f}% "
            f"NMSE_O={100*s_kstar['nmse_lost']:5.2f}% | pc med/p90/max={100*s_kstar['pc_median']:5.2f}/{100*s_kstar['pc_p90']:5.2f}/{100*s_kstar['pc_max']:5.2f}% ({s_kstar['worst_channel']})"
        )

        # Alternative placements
        alt = dict(case=case, label=label, rho_max=rho, ks_available=ks)
        for m in ("greedy", "spod_qr", "pod_qr"):
            mrows, mg0 = rows_for(d, m)
            mks = [r["k"] for r in mrows]
            alt[f"k_sig_{m}"] = first_k(mks, [r["groups"][mg0]["nmse_sig"] for r in mrows])
            alt[f"k_raw_{m}"] = first_k(mks, [r["groups"][mg0]["nmse_all"] for r in mrows])
        # random median across draws per k
        rnd_sig, rnd_raw = [], []
        for k in ks:
            rdraws = [r["groups"][g0] for r in d["rows"] if r["k"] == k and r["method"].startswith("random")]
            rnd_sig.append(float(np.median([x["nmse_sig"] for x in rdraws])) if rdraws else None)
            rnd_raw.append(float(np.median([x["nmse_all"] for x in rdraws])) if rdraws else None)
        alt["k_sig_random_med"] = first_k(ks, rnd_sig)
        alt["k_raw_random_med"] = first_k(ks, rnd_raw)
        summary["alt_placements"].append(alt)

    print("\n=== 2. BERGSOYSUND AT PREDICTED COUNTS & SSI-COV COMPARISON ===")
    mac = json.loads((RESULTS / "modal" / "berg_mac.json").read_text(encoding="utf-8"))
    for ax in ("x", "y", "z"):
        d = load_case(f"bergsoysund_{ax}")
        rows, g0 = rows_for(d, "greedy")
        rho = int(d["rho_max"]["sig"]["0.01"])
        by_k = {r["k"]: summarize_row(d, r, g0) for r in rows}
        summary["berg_exact"][ax] = {
            "rho_max": rho,
            "at_rho": by_k[rho],
            "at_rho_plus1": by_k.get(rho + 1),
            "at_rho_minus1": by_k.get(rho - 1),
            "all_k": {str(k): {"nmse_sig": v["nmse_sig"], "nmse_all": v["nmse_all"], "nmse_lost": v["nmse_lost"], "pc_max": v["pc_max"]} for k, v in by_k.items()},
        }
        r_rho = by_k[rho]
        print(
            f"Bergsoysund {ax}: rho={rho} -> NMSE_s={100*r_rho['nmse_sig']:.2f}%, raw={100*r_rho['nmse_all']:.2f}%, "
            f"NMSE_O={100*r_rho['nmse_lost']:.2f}%, pc_med={100*r_rho['pc_median']:.2f}%, pc_max={100*r_rho['pc_max']:.2f}% ({r_rho['worst_channel']})"
        )
        n_ssi = int(mac["n_ssi"][ax])
        summary["ssi_comparison"][ax] = {
            "n_ssi": n_ssi,
            "n_channels": int(d["n"]),
            "feasible": n_ssi < int(d["n"]),
            "at_n_ssi": by_k.get(n_ssi),
            "at_max_k13": by_k[13],
        }
        if n_ssi in by_k:
            rs = by_k[n_ssi]
            print(f"   SSI-cov k={n_ssi}: NMSE_s={100*rs['nmse_sig']:.2f}%, raw={100*rs['nmse_all']:.2f}%, NMSE_O={100*rs['nmse_lost']:.2f}%")
        else:
            r13 = by_k[13]
            print(f"   SSI-cov k={n_ssi} (> 14 available channels); max k=13 gives NMSE_s={100*r13['nmse_sig']:.2f}%, raw={100*r13['nmse_all']:.2f}%")

    print("\n=== 3. HBTA k=5: HARDEST OF 53 OMITTED CHANNELS ===")
    d_hbta = load_case("hbta_z_allUDS")
    rows_h, g0_h = rows_for(d_hbta, "greedy")
    r5 = next(r for r in rows_h if r["k"] == 5)
    pc5 = r5["groups"][g0_h]["per_channel"]
    ranked = sorted(((d_hbta["names"][int(idx)], int(idx), float(val)) for idx, val in pc5.items()), key=lambda x: x[2], reverse=True)
    summary["hbta_k5_channels"] = [dict(rank=i + 1, name=nm, idx=idx, nmse=val) for i, (nm, idx, val) in enumerate(ranked)]
    print(f"Retained 5 sensors: {r5['sensors']}")
    print("Top 12 hardest omitted channels at k=5:")
    for item in summary["hbta_k5_channels"][:12]:
        print(f"  #{item['rank']:2d} {item['name']:6s} (idx {item['idx']:2d}): NMSE = {100*item['nmse']:6.2f}%")
    vals5 = np.array([x["nmse"] for x in summary["hbta_k5_channels"]])
    print(f"Summary over 53 omitted channels: min={100*vals5.min():.2f}%, med={100*np.median(vals5):.2f}%, p90={100*np.percentile(vals5,90):.2f}%, max={100*vals5.max():.2f}%, >5%: {(vals5>0.05).sum()}, >10%: {(vals5>0.10).sum()}, >20%: {(vals5>0.20).sum()}")

    print("\n=== 4. ALTERNATIVE SENSOR PLACEMENTS ===")
    for a in summary["alt_placements"]:
        print(
            f"{a['label']:24s} | rho={a['rho_max']:2d} | k*(NMSE_s): greedy={a['k_sig_greedy']}, "
            f"spod_qr={a['k_sig_spod_qr']}, pod_qr={a['k_sig_pod_qr']}, random_med={a['k_sig_random_med']}"
        )

    print("\n=== 5. BERGSOYSUND TIME-BLOCKED SPLIT CURVES ===")
    for ax in ("x", "y", "z"):
        tb_path = RESULTS / "reconstruction" / f"bergsoysund_{ax}_timeblock.json"
        d = json.loads(tb_path.read_text(encoding="utf-8"))
        rows, g0 = rows_for(d, "greedy")
        ks = [r["k"] for r in rows]
        curve = [
            dict(
                k=r["k"],
                nmse_all=float(r["groups"][g0]["nmse_all"]),
                nmse_sig=float(r["groups"][g0]["nmse_sig"]),
                nmse_lost=float(r["groups"][g0]["nmse_lost"]),
                eta_O=float(r["eta_O"]),
            )
            for r in rows
        ]
        summary["berg_timeblock"][ax] = dict(
            rho_max=int(d["rho_max"]["sig"]["0.01"]),
            eta_n=float(d["eta_n"]),
            L_sat=int(d["L_sat"]),
            ks=ks,
            k_sig=first_k(ks, [c["nmse_sig"] for c in curve]),
            k_raw=first_k(ks, [c["nmse_all"] for c in curve]),
            curve=curve,
        )
        tb = summary["berg_timeblock"][ax]
        print(f"Timeblock {ax}: rho={tb['rho_max']}, eta_n={tb['eta_n']:.4f}, L={tb['L_sat']}, ks={ks}, k_sig={tb['k_sig']}, k_raw={tb['k_raw']}")
        for c in curve:
            print(f"   k={c['k']:2d}: raw={100*c['nmse_all']:6.2f}%, sig={100*c['nmse_sig']:6.2f}%, eta_O={100*c['eta_O']:5.2f}%, lost={100*c['nmse_lost']:6.2f}%")

    (OUT / "saved_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT / 'saved_metrics.json'}")


if __name__ == "__main__":
    main()
