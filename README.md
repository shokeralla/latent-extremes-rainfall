# Identifiability of latent extremes from multiple rainfall products under measurement error

Code and data for the paper by Alshaikh A. Shokeralla (submitted to Environmental and Ecological Statistics). Version 5.1.

## How to run

```
pip install -r requirements.txt
sh run_all.sh
```

This package reproduces every table and figure of the manuscript from the extracted data.

## Contents

| Path | What it is |
|---|---|
| `data/raw/daily_*.csv.gz` | Daily rainfall (mm) at the 13 grid cells containing the WMO stations, 1981–2024, as exported from Google Earth Engine (CHIRPS v2.0, ERA5-Land daily aggregates, IMERG V07 Final summed to daily, PERSIANN-CDR) |
| `data/daily_wide_1981_2024.csv.gz` | Same data, one row per site and day (built by `code/prepare_data.py`) |
| `data/ghcn_daily.csv`, `data/ghcn_annmax.csv`, `data/gsod_daily.csv` | Gauge records from the public GHCN-Daily and GSOD archives (BigQuery public datasets); only 1981–1990 GHCN data are used (see manuscript Section 2.3) |
| `extraction/*.ipynb` | Colab notebooks used to extract the product and gauge series |
| `sim/ttcsim.c` | Simulation engine for tail triple collocation (Section 6.4) |
| `code/ttc_lib.py` | Estimator, recentred bootstrap J test (Python, used for the application) |
| `code/descriptive.py` | Section 2 and Table 2 |
| `code/application.py` | Section 7: chi(u), chi-bar, tail triple collocation, per-site and leave-one-site-out analyses, zero-rainfall sensitivity, GPD shapes |
| `code/summarise_sim.py`, `code/tables.py`, `code/figures.py` | Simulation summaries, LaTeX table rows, Figures 1–3 |
| `code/application_checks.py`, `code/shape_checks.py`, `code/lag_check.py`, `code/gauge_quality.py` | Robustness checks: per-site and leave-one-out analyses at three thresholds, weights, ties, floor, period split, GPD shapes (999 bootstrap samples), day-offset check, gauge quality report. Table 7 of the manuscript is built from `results/shape_checks.json`; the shape block in `results/application.json` (200 bootstrap samples) is kept only for comparison |
| `code/target_sigma.py` | Finite-threshold target sigma_k(u) by numerical integration and coverage of the bootstrap intervals for it |
| `code/independent_sim.py` | Independent Python re-implementation of selected simulation scenarios (different RNG, ranking and solver) |
| `tests/test_core.py` | Unit tests of the estimation code |
| `CHECKSUMS.sha256` | SHA-256 checksums of data and result files |
| `code/theory/*.py` | Numerical checks of the theoretical results (Tables 4–6, Proposition 2, Propositions 6–7 examples) |
| `results/` | Outputs (JSON) of the published run |
| `run_all.sh` | Runs everything |

## Running

```sh
pip install -r requirements.txt
sh run_all.sh            # full run, several hours on two cores
QUICK=1 sh run_all.sh    # small check run (minutes); numbers differ from the paper
```
`JOBS=n` sets the number of parallel simulation jobs; `THEORY=0` skips the theory checks.

The published results were produced with Python 3.13, numpy 2.5, scipy 1.18, pandas 3.1, matplotlib 3.11 and gcc 13.3. All random seeds are fixed in the code. A rebuild in a clean environment, with the simulation compiled without `-march=native`, reproduced the published results exactly (`results/repro_check/`).

## Notes on methods

* All products were aggregated in Earth Engine to a common 0.25 degree grid by area-weighted means (see `extraction/`).
* Exceedances are defined within site by the empirical u-quantile, recomputed in every bootstrap sample.
* The bootstrap resamples whole years (June–September seasons) jointly across all sites.
* The J test uses a recentred bootstrap (Hall and Horowitz, 1996) with the non-negativity constraint imposed;
  the chi-square p-value is reported only for comparison.
* Tail triple collocation scores in the application are threshold-dependent disagreement scores,
  not estimates of measurement-error parameters (see manuscript Section 7.3).

## Software versions and run time

Clean-environment check (fresh virtual environment, December 2026): Python 3.13, numpy 2.5.5, scipy 1.18.1,
pandas 3.1.2, matplotlib 3.11.2; C engine built with `gcc -O3` (no `-march=native`). On two CPU cores:
data preparation about 1 min, each simulation scenario (2000 replicates, B = 999) 4-7 min, `application.py`
about 30 min, `application_checks.py` about 15 min, `shape_checks.py` about 2 min. The full `run_all.sh` takes
several hours because of the simulation scenarios. Results of the clean-environment check are in
`results/repro_check/`.

## Integrity

`CHECKSUMS.sha256` lists SHA-256 checksums of the data and result files (`sha256sum -c CHECKSUMS.sha256`).
