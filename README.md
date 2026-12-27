# Spectral Rank for Spatial Compression in Structural Virtual Sensing

Analysis code for Chung Thanh Truong and Thanh Tien Bui, [*Sensors* **27**(1), 115](https://www.mdpi.com/1424-8220/27/1/115), published online 25 December 2026. [DOI](https://doi.org/10.3390/s0004717019)

How many sensors can reconstruct the remaining channels within a given error budget? The scripts compare the spectral rank estimated from healthy records with the sensor count required by a multi-lag FIR estimator on four structures.

## Quick start

Use Python 3.12 in a virtual environment. Run commands from the repository root. The synthetic test and method diagram need no measurements or saved results.

```sh
python -m pip install -r requirements.txt
python -X utf8 code/test_ssi_cov.py
python -X utf8 code/fig_method_flowchart.py
```

## Reproduce the reported numbers

Saved results are separate from the source tree. Extract the companion archive `VS8_saved_results.zip` at the repository root. It supplies the results/ directory, including the layout used to draw the structures.

```sh
python -m zipfile -e VS8_saved_results.zip .
python -X utf8 code/reproduce_paper_numbers.py
python -X utf8 code/fig_spectral_rank_steps.py
python -X utf8 code/fig_berg_reconstruction_test.py
python -X utf8 code/fig_berg_sensor_comparison.py
python -X utf8 code/channel_metrics.py
python -X utf8 code/fig_robustness.py
```

Table 3 should report a mean absolute difference of 0.50 sensors across eight cases at the 5% error threshold. Figures go to `figures/`. The metrics script regenerates its JSON output.

## Run the analysis on measurements

Set `VS8_DATA_ROOT` to a directory containing the following paths, or use `data/` in this folder. The directory names follow the original data layout.

| Dataset | Relative path |
| --- | --- |
| [LUMO](https://doi.org/10.25835/0027803) | `13_Tower_LUMO_Lattice_24m/DATA/blocks_200hz/*.npz` (preprocessed blocks) |
| [Bergsøysund](https://doi.org/10.5281/zenodo.8051201) | `02_Bridge_Bergsoysund_Floating/data/` containing `data_10Hz.h5` and `modal_model_bergsoysund.npz` |
| [Route 345](https://doi.org/10.5281/zenodo.13737790) | `08_Bridge_Route345_Wireless/Rt345Bridge.h5` |
| [Hell Bridge Test Arena](https://doi.org/10.5281/zenodo.14632942) | `05_Bridge_Hell_Railway_Truss/DATA/data_100Hz.h5` |

The loaders expect prepared files. Downloaded datasets may require conversion to the formats in `code/loaders.py` and `code/shared/`. The main experiments write new results, so use a separate working copy to preserve the reference outputs.

```sh
python -X utf8 code/run_analysis.py lumo
python -X utf8 code/run_analysis.py bergsoysund
python -X utf8 code/run_analysis.py route345
python -X utf8 code/run_analysis.py hbta
python -X utf8 code/berg_full_grid.py
```

See `code/spectral_fir.py` for spectral estimation, sensor selection and reconstruction. Additional sensitivity, bootstrap and causality analyses are in `code/robustness_checks.py`. The noise-floor plot requires Route 345 measurements. The structure plot also uses Bergsøysund data and the derived LUMO and HBTA geometry in `results/structures/layout.json`.
