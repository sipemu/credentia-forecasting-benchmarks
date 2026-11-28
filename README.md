# FETS benchmark with credentia

credentia (Bayesian inference in Rust, by data-zoo; proprietary, not in this repo) on the
public part of the FETS energy forecasting benchmark: Obermeier et al., "FETS Benchmark:
Foundation Models Enable Scalable and Generalizable Energy Time Series Forecasting",
arXiv 2604.22328; code https://github.com/smAIL-WS/Energy_Benchmark_TSFM_pub (MIT, used at
commit 21244652); data https://doi.org/10.5281/zenodo.19418721 (CC-BY-4.0; six series
CC BY-NC / BY-NC-SA).

**Result (v7, rolling retraining):** on 28 public series and 8,820 windows identical to the
published ones, median NRMSE 0.425 (Chronos-2 0.410, TabPFN-TS 0.421, TimesFM 0.504);
second by mean rank per window (2.31, after Chronos-2 2.07). On the 17 series with weather:
NRMSE 0.344 vs Chronos-2 0.340 and TiRex-2 0.342, ahead of fine-tuned Chronos-2, tuned
XGBoost and random forest. Details and every round below.

## Reproducing
No data or forecasts are in this repo (size, and non-commercial licences of some series).
1. `git clone https://github.com/smAIL-WS/Energy_Benchmark_TSFM_pub upstream`; download both
   FETS releases into `data/` (`data/published/`, with `Weather_OpenMeteo/` from v2).
2. Python env with polars, numpy, pyyaml: `scripts/prepare.py`, `scripts/match.py`,
   `scripts/export.py`, `scripts/prepare_weather.py`, `scripts/locations.py`.
3. `fets-credentia/` needs the credentia crate at the path in its `Cargo.toml` (not public).
   `cargo build --release`, then `scripts/final_run_v7.sh` (about 40 min on 8 cores).
4. Scores: `scripts/score.py`, `scripts/winloss.py`; Chronos-2 forecasts for the report:
   `scripts/chronos2_reproduce.py` (chronos-forecasting 2.3.2).
`results/` holds the scores of every final run (metrics only).


## Model (frozen before the evaluation run)
Standardized data: slow local level + AR(1) (φ = 0.98) + stochastic daily Fourier
seasonality (≤10 harmonics) + stochastic weekly Fourier (4 harmonics, context ≥ 2
weeks) + regression on calendar effects (off-day, Saturday, off-day × daily
profile). Noise variances: Gamma priors, learned by VMP (`StateSpace::vmp`) once per
(series, context), on data before the evaluation block. Per window: exact Kalman
smoother; Gaussian predictive → q0.1/0.5/0.9, predictive mean as point forecast.
Transform (identity or ln(y + 0.1·ȳ)) picked per (series, context) by pinball loss
on 3 validation forecasts in the gap between learning and evaluation.
No weather covariates (Open-Meteo caches aren't in the Zenodo release).

## Fairness
- Windows identical to upstream (35 shifts 5500→1001/132, ctx 672/2000/8000,
  h 96/192/288); verified: our seasonal-naive NRMSE equals upstream's
  `baseline_NRMSE` on all 8 820 matched windows.
- Model variant chosen on a dev split only (shifts 8100–6000, horizons end before
  the evaluation block): `scripts/dev_runs.sh`, `scripts/dev_compare.py`.
  Final evaluation run once: `scripts/final_run.sh`; scored by `scripts/score.py`
  (metrics copied from `upstream/2_evaluation/evaluator.py`).
- Comparisons are paired on identical windows against the published
  per-window results (`upstream/results/*.csv`, weather_source nwp or none).

## Results (median over windows, 28 matched public series)
See `results/paired_summary.csv`, `results/nrmse_by_class.csv`.

| model | NRMSE | nCRPS | mean rank |
|---|---|---|---|
| Chronos-2 (covariate) | 0.410 | 0.449 | 1.93 |
| TabPFN-TS (covariate) | 0.421 | 0.475 | 2.47 |
| TimesFM (covariate)   | 0.504 | 0.575 | 2.83 |
| credentia (no weather)| 0.609 | 0.646 | 2.77 |

## v2: weather + BART hybrid + calibration (2026-11-27)
Weather from FETS dataset v2 (Zenodo 21295408, `Weather_OpenMeteo/`), injected per
window with upstream's `apply_gps_weather` ("nwp": hist_fc context, ECMWF run at t0
for the horizon), plus the in-file weather of the Energy Forecasting Competition and
Hong Kong PV series (`scripts/prepare_weather.py`). Model chosen on the dev split
(`scripts/dev_runs_v2.sh`): BART(calendar + weather) → state space on residuals,
per-series transform and interval width κ from pre-evaluation validation.
Final run once: `scripts/final_run_v2.sh`; `results/final_v2_summary.txt`,
`results/winloss_vs_chronos2.csv`.

| model | NRMSE | nCRPS | mean rank |
|---|---|---|---|
| Chronos-2 (covariate) | 0.410 | 0.449 | 1.93 |
| TabPFN-TS (covariate) | 0.421 | 0.475 | 2.46 |
| credentia v2 | 0.492 | 0.534 | 2.73 |
| TimesFM (covariate) | 0.504 | 0.575 | 2.89 |
| credentia v1 (no weather) | 0.609 | 0.646 | — |

## v3: AR(1) φ and time-of-day spread picked per series (2026-11-27)
Dev split round 3 (`scripts/dev_runs_v3.sh`): per-GPS-point weather for BART was
rejected (worse on dev); φ ∈ {0.9, 0.95, 0.98, 0.995} and a time-of-day spread
switch, each picked per (series, context) on validation windows, were kept.
Final run once: `scripts/final_run_v3.sh`.

| model | NRMSE | nCRPS | mean rank |
|---|---|---|---|
| Chronos-2 (covariate) | 0.410 | 0.449 | 1.95 |
| TabPFN-TS (covariate) | 0.421 | 0.475 | 2.49 |
| credentia v3 | 0.486 | 0.515 | 2.66 |
| TimesFM (covariate) | 0.504 | 0.575 | 2.91 |

vs Chronos-2 per series: 1 win, 5 par, 22 lose; v3 better than v2 on 19 of 28 series.

## v4: Open-Meteo weather interpolated to 15 min (2026-11-27)
Feature check (report section "Do the weather features line up"): upstream holds the
hourly Open-Meteo weather flat over each hour; PV/wind targets follow it by 2–3 steps.
Dev split round 4 (`scripts/dev_runs_v4.sh`): linear interpolation between full hours (J)
kept; an extra one-hour-ahead copy (K) rejected. Final run once: `scripts/final_run_v4.sh`
(only the 15 Open-Meteo series re-forecast; a control series reproduced v3 exactly).

| model | NRMSE | nCRPS | mean rank |
|---|---|---|---|
| Chronos-2 (covariate) | 0.410 | 0.449 | 1.98 |
| TabPFN-TS (covariate) | 0.421 | 0.475 | 2.52 |
| credentia v4 | 0.469 | 0.507 | 2.58 |
| TimesFM (covariate) | 0.504 | 0.575 | 2.93 |

vs Chronos-2 per series: 2 win, 5 par, 21 lose.

## v5: training mode (2026-11-27)
BART fitted once per series on up to a year (35,040 steps) of history ending before the
context of the earliest validation window (stricter than upstream's cutoff); the state
space per window on its residuals. Dev split round 7 (`scripts/dev_runs_v7.sh`): better
than v4 on 9 of 12 series (NRMSE) and 10 of 12 (nCRPS); day of year (TD) rejected.
Final run once: `scripts/final_run_v5.sh`.

| model | NRMSE | nCRPS | mean rank |
|---|---|---|---|
| Chronos-2 (covariate) | 0.410 | 0.449 | 2.04 |
| credentia v5 (training mode) | 0.443 | 0.497 | 2.42 |
| TabPFN-TS (covariate) | 0.421 | 0.475 | 2.58 |
| TimesFM (covariate) | 0.504 | 0.575 | 2.96 |

Training-mode category (17 series with weather): credentia v5 0.361 / 0.500 vs fine-tuned
Chronos-2 0.403 / 0.528, XGBoost 0.480 / 0.676, random forest 0.582 / 0.987.
vs Chronos-2 per series: 4 win, 11 par, 13 lose; v5 better than v4 on 21 of 28.

## v6: BART source picked per series (2026-11-27)
Window BART or trained BART per (series, context) on 6 validation windows. Final run once:
NRMSE 0.448, nCRPS 0.489 (v5: 0.443 / 0.497): better intervals, slightly worse points.

## v7: rolling retraining (2026-11-28)
v5 with BART retrained per (series, shift) on up to a year of history ending at the
shift's earliest forecast origin (`len − shift − 288`); a category of its own, since
upstream's training baselines are trained once. Dev split round 9 (`scripts/dev_runs_v9.sh`):
better than v5 on 11 of 12 series (NRMSE). Final run once: `scripts/final_run_v7.sh`
(1,050 retrainings).

| model | NRMSE | nCRPS | mean rank |
|---|---|---|---|
| Chronos-2 (covariate) | 0.410 | 0.449 | 2.07 |
| credentia v7 (rolling retraining) | 0.425 | 0.483 | 2.31 |
| TabPFN-TS (covariate) | 0.421 | 0.475 | 2.63 |
| TimesFM (covariate) | 0.504 | 0.575 | 2.99 |

17 series with weather: credentia v7 0.344 / 0.477, Chronos-2 0.340 / 0.455, TiRex-2 0.342 / 0.472.
vs Chronos-2 per series: 6 win, 11 par, 11 lose; credentia better on 13 of 28 series by median NRMSE.

## Rejected on the dev split after v7 (2026-11-28)
- Round 10 (`scripts/dev_runs_v10.sh`): solar geometry for BART (sun height, Haurwitz
  clear-sky radiation, clear-sky index; locations in `scripts/locations.py`). Better than
  v7 on 4 of 12 series (NRMSE), worse on the PV series it was meant for.
- Round 11 (`scripts/dev_runs_v11.sh`): empirical error quantiles from the validation
  windows in place of normal quantiles. nCRPS better on 1 of 12 series; three validation
  windows are too few for a full error distribution, the width factor κ is more robust.

**Final model: v7** (rolling retraining). Ranking on the 17 series with weather (11 models,
mean rank per window, NRMSE): Chronos-2 4.13, credentia v7 4.48, TiRex-2 4.54, Chronos-2
fine-tuned 5.33, TabPFN-TS 5.59, XGBoost 6.24–6.73, TimesFM 6.83, random forest 7.76–7.90.

## Chronos-2 forecasts in the report
FETS publishes only per-window scores. `scripts/chronos2_reproduce.py` (venv `.venv-chronos`,
chronos-forecasting 2.3.2, CPU) reruns Chronos-2 in covariate mode with upstream's own
loader, weather injection and wrapper for the report's 84 windows; the reproduced NRMSE
matches the published one within 1% in 83 of 84 windows (largest difference 2%, CPU vs GPU).
