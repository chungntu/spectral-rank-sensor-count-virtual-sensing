"""Bergsøysund reconstruction tests on the full grid k = 1..13.

Use the same training records, seed and FIR window selection as run_analysis.py.
Save the full grid separately in results/berg_full_grid/.

    python -X utf8 code/berg_full_grid.py
"""
import time

import run_analysis

run_analysis.OUT = run_analysis.loaders.RESULTS / "berg_full_grid"
run_analysis.OUT.mkdir(parents=True, exist_ok=True)
run_analysis.CFG["bergsoysund"]["k_list"] = list(range(1, 14))

if __name__ == "__main__":
    t0 = time.time()
    run_analysis.run_bergsoysund()
    run_analysis.log(f"done bergsoysund full grid in {time.time() - t0:.0f}s")
