"""Print every number reported in the tables and results text of the paper, from the saved result files only.

Run from the package root:

    python -X utf8 code/reproduce_paper_numbers.py

No measured data are needed. The result files are written by the analysis scripts listed in README.md; this script
only reads them. Bergsøysund uses the full grid k = 1..13 (results/berg_full_grid), the other structures the grid of
results/reconstruction, as in the paper.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
TAU = 0.05
CASES = [("lumo_x", "LUMO x"), ("lumo_y", "LUMO y"), ("bergsoysund_x", "Bergsøysund x"), ("bergsoysund_y", "Bergsøysund y"),
         ("bergsoysund_z", "Bergsøysund z"), ("route345_y_foldA", "Route 345 y"), ("route345_z_foldA", "Route 345 z"),
         ("hbta_z_allUDS", "HBTA z, both positions")]


def load(case):
    full = R / "berg_full_grid" / f"{case}.json"
    path = full if full.exists() else R / "reconstruction" / f"{case}.json"
    return json.load(open(path, encoding="utf-8"))


def greedy(d):
    rows = sorted((r for r in d["rows"] if r["method"] == "greedy"), key=lambda r: r["k"])
    g0 = next(g for g in rows[0]["groups"] if g.startswith("healthy"))
    return rows, g0


def first(ks, vals, tau=TAU):
    return next((k for k, v in zip(ks, vals) if v is not None and v <= tau), None)


def within(a, b):
    return a is not None and b is not None and abs(a - b) <= 1


def main():
    pca = json.load(open(R / "comparisons" / "pca_rank_energy.json", encoding="utf-8"))["rows"]
    checks = {}
    for s in ("lumo", "bergsoysund", "route345", "hbta"):
        checks.update(json.load(open(R / "rank_sensitivity" / f"rank_checks_{s}.json", encoding="utf-8"))["cases"])

    rec = {}
    for case, label in CASES:
        d = load(case)
        rows, g0 = greedy(d)
        ks = [r["k"] for r in rows]
        rec[case] = dict(
            label=label, rho=d["rho_max"]["sig"]["0.01"],
            k_sig=first(ks, [r["groups"][g0]["nmse_sig"] for r in rows]),
            k_raw=first(ks, [r["groups"][g0]["nmse_all"] for r in rows]),
            k_hat=first(ks, [r["r_spec_sig_all"] for r in rows]),
            pca90=pca[case]["pca_sig_90"], pca95=pca[case]["pca_sig_95"],
            boot=d["bootstrap"][g0]["sig"]["k_need_ci_tau=0.05"])

    print("Table 3. Predicted and required numbers of sensors (5 % pooled, noise-adjusted error)")
    print(f"{'case':26s} {'rho_max':>8s} {'global90':>9s} {'k*':>4s} {'k_hat':>6s}  bootstrap k* (2.5/50/97.5 %)")
    for r in rec.values():
        print(f"{r['label']:26s} {r['rho']:8d} {r['pca90']:9d} {r['k_sig']:4d} {r['k_hat']:6d}  {r['boot']}")
    n = len(rec)
    for key, name in (("rho", "spectral rank"), ("pca90", "global rank 90 %"), ("pca95", "global rank 95 %"), ("k_hat", "direct estimate")):
        hits = sum(within(r[key], r["k_sig"]) for r in rec.values())
        mae = sum(abs(r[key] - r["k_sig"]) for r in rec.values()) / n
        print(f"  {name:18s}: within one sensor in {hits}/{n}, mean absolute difference {mae:.2f}")
    print("  direct estimate never above k*:", all(r["k_hat"] <= r["k_sig"] for r in rec.values()))

    print("\nTable 4. Agreement within one sensor under other spectral-rank settings")
    conv = lambda c, key: c["conventions"][key]
    settings = [("1 % threshold, 80 % energy", lambda c: conv(c, "eps=0.01|frac=0.8")),
                ("1 % threshold, 90 % energy (baseline)", lambda c: conv(c, "eps=0.01|frac=0.9")),
                ("1 % threshold, 95 % energy", lambda c: conv(c, "eps=0.01|frac=0.95")),
                ("0.1 % threshold, 80 % energy", lambda c: conv(c, "eps=0.001|frac=0.8")),
                ("0.1 % threshold, 90 % energy", lambda c: conv(c, "eps=0.001|frac=0.9")),
                ("0.1 % threshold, 95 % energy", lambda c: conv(c, "eps=0.001|frac=0.95")),
                ("Welch segment halved", lambda c: c["resolution"]["0.5"]["rho_max"]),
                ("Welch segment doubled", lambda c: c["resolution"]["2.0"]["rho_max"]),
                ("95th percentile instead of maximum", lambda c: round(c["resolution"]["1.0"]["rho_p95"]))]
    for name, f in settings:
        hits = sum(within(f(checks[case]), r["k_sig"]) for case, r in rec.items())
        print(f"  {name:38s}: {hits}/{n}")

    print("\nTable 5. Required number of sensors, noise-adjusted and raw pooled error")
    for r in rec.values():
        print(f"  {r['label']:26s} {r['k_sig']:4d} {r['k_raw']:4d}")
    print(f"  spectral rank within one sensor: noise-adjusted {sum(within(r['rho'], r['k_sig']) for r in rec.values())}/{n}, "
          f"raw {sum(within(r['rho'], r['k_raw']) for r in rec.values())}/{n}")

    print("\nValues quoted in the text")
    rows, g0 = greedy(load("bergsoysund_y"))
    e = {r["k"]: 100 * r["groups"][g0]["nmse_sig"] for r in rows}
    print(f"  Bergsøysund y: median error {e[5]:.2f} % at k = 5, {e[6]:.2f} % at k = 6")
    rows, g0 = greedy(load("lumo_x"))
    g = rows[0]["groups"][g0]
    print(f"  LUMO x, one sensor: median raw pooled NMSE {100 * g['nmse_all']:.2f} %, largest record {100 * max(g['nmse_all_records']):.2f} %")
    rows, g0 = greedy(load("route345_y_foldA"))
    print(f"  Route 345 y, six sensors: median noise-adjusted error {100 * rows[5]['groups'][g0]['nmse_sig']:.2f} %")
    d = load("route345_y_foldA")
    print(f"  Route 345 y: rho_max {d['rho_max']['raw']['0.01']} on the raw spectrum, {d['rho_max']['sig']['0.01']} after noise-floor removal")

    print("\nTime-blocked split, Bergsøysund (train Mar-May 2015, test Dec 2017-Aug 2018)")
    for ax in "xyz":
        d = json.load(open(R / "reconstruction" / f"bergsoysund_{ax}_timeblock.json", encoding="utf-8"))
        rows, g0 = greedy(d)
        ks = [r["k"] for r in rows]
        print(f"  {ax}: rho_max {d['rho_max']['sig']['0.01']}, k* noise-adjusted {first(ks, [r['groups'][g0]['nmse_sig'] for r in rows])}, "
              f"raw {first(ks, [r['groups'][g0]['nmse_all'] for r in rows])}, noise share {d['eta_n']:.3f}")

    mac = json.load(open(R / "modal" / "berg_mac.json", encoding="utf-8"))
    print("\nOne sensor per SSI-cov mode, Bergsøysund:", mac["n_ssi"])


if __name__ == "__main__":
    main()
