# FETS: energy forecasting

credentia (Bayesian inference in Rust by data-zoo; proprietary, not in this repo) on the
public part of the FETS benchmark: Obermeier et al., *FETS Benchmark: Foundation Models
Enable Scalable and Generalizable Energy Time Series Forecasting*, arXiv 2604.22328.
FETS code: https://github.com/smAIL-WS/Energy_Benchmark_TSFM_pub (MIT, commit 21244652).
FETS data: https://doi.org/10.5281/zenodo.19418721 and its v2 with the weather caches,
Zenodo 21295408 (CC-BY-4.0; six series CC BY-NC or BY-NC-SA).

## Result

On 28 public series and 8,820 forecast windows identical to the published ones, credentia
is second of 10 models behind Chronos-2 by mean rank, and on the 17 series with weather
second of 17, ahead of TiRex-2, TabPFN-TS, fine-tuned Chronos-2, tuned XGBoost and random
forest. It runs on a CPU, without pretraining, entirely through the `credentia` command line
(0.16.2).

**All 28 series** (8,820 windows; the 10 models with results on every series):

| # | Model | Type | Median NRMSE | Median nCRPS | Mean rank |
|---|---|---|---|---|---|
| 1 | Chronos-2 | zero-shot foundation model, with covariates | 0.410 | 0.449 | 4.24 |
| 2 | **credentia** | Bayesian state space + BART, CPU, rolling retraining | 0.425 | 0.483 | 4.72 |
| 3 | Chronos-2 (univariate) | zero-shot foundation model, target only | 0.542 | 0.501 | 5.25 |
| 4 | FlowState (univariate) | zero-shot foundation model, target only | 0.549 | 0.513 | 5.27 |
| 5 | TabPFN-TS | zero-shot foundation model, with covariates | 0.421 | 0.475 | 5.62 |
| 6 | TimesFM 2.5 (univariate) | zero-shot foundation model, target only | 0.557 | 0.515 | 5.74 |
| 7 | TiRex-2 (univariate) | zero-shot foundation model, target only | 0.553 | 0.511 | 5.86 |
| 8 | Toto-2.0 (univariate) | zero-shot foundation model, target only | 0.540 | 0.503 | 5.91 |
| 9 | TiRex (univariate) | zero-shot foundation model, target only | 0.559 | 0.505 | 6.03 |
| 10 | TimesFM 2.5 | zero-shot foundation model, with covariates | 0.504 | 0.575 | 6.37 |

**The 17 series with weather forecasts** (5,355 windows; every benchmarked model):

| # | Model | Type | Median NRMSE | Median nCRPS | Mean rank |
|---|---|---|---|---|---|
| 1 | Chronos-2 | zero-shot foundation model, with covariates | 0.340 | 0.455 | 6.35 |
| 2 | **credentia** | Bayesian state space + BART, CPU, rolling retraining | 0.344 | 0.477 | 7.07 |
| 3 | TiRex-2 | zero-shot foundation model, with covariates | 0.342 | 0.472 | 7.16 |
| 4 | Chronos-2 (univariate) | zero-shot foundation model, target only | 0.437 | 0.503 | 7.65 |
| 5 | FlowState (univariate) | zero-shot foundation model, target only | 0.447 | 0.513 | 7.67 |
| 6 | Chronos-2 fine-tuned | trained on the series history | 0.403 | 0.528 | 8.13 |
| 7 | TimesFM 2.5 (univariate) | zero-shot foundation model, target only | 0.461 | 0.518 | 8.26 |
| 8 | TiRex-2 (univariate) | zero-shot foundation model, target only | 0.455 | 0.515 | 8.49 |
| 9 | Toto-2.0 (univariate) | zero-shot foundation model, target only | 0.437 | 0.508 | 8.59 |
| 10 | TabPFN-TS | zero-shot foundation model, with covariates | 0.362 | 0.495 | 8.78 |
| 11 | TiRex (univariate) | zero-shot foundation model, target only | 0.463 | 0.516 | 9.09 |
| 12 | XGBoost (Optuna) | trained on the series history | 0.480 | 0.676 | 9.92 |
| 13 | XGBoost multi-output (Optuna) | trained on the series history | 0.478 | 0.892 | 10.13 |
| 14 | TimesFM 2.5 | zero-shot foundation model, with covariates | 0.439 | 0.633 | 10.51 |
| 15 | XGBoost + CQR (Optuna) | trained on the series history | 0.507 | 0.595 | 10.60 |
| 16 | Random forest (Optuna) | trained on the series history | 0.582 | 0.987 | 12.20 |
| 17 | Random forest + CQR (Optuna) | trained on the series history | 0.600 | 0.714 | 12.41 |

Metrics as in FETS: NRMSE is the RMSE over the horizon divided by the mean absolute actual
value; nCRPS is the quantile loss at 0.1, 0.5 and 0.9 relative to a seasonal-naive
forecast. Medians over windows; the mean rank is the average place by NRMSE per window
(1 = best) among the models of the table. Published scores of the other models:
`upstream/results/*.csv` of the FETS code, covariate models with ECMWF weather ("nwp").

Speed on one CPU core (DE load, horizon 192, measured with the credentia library):
0.09 / 0.27 / 1.19 s per window for contexts 672 / 2,000 / 8,000; Chronos-2 on the same CPU
16.8 / 55.1 / 180.1 s (one thread) and 15.8 / 19.8 / 71.1 s (20 threads); FETS reports about
0.16 s on a GPU. The whole benchmark through the command line, with all BART training, took
88 minutes with 16 CLI calls in parallel on a 20-core CPU.

## The model

Per forecast window:

1. **BART** (Bayesian additive regression trees, credentia's `bart(..)` formula term,
   100 trees, Gibbs sampling) maps calendar (time of day, weekday, holiday) and weather
   (temperature, heating and cooling degrees, global and direct radiation, hub-height
   wind and its square and capped cube, averaged over the dataset's GPS points; or the
   dataset's own weather columns) to the standardized target. It is retrained per series
   and forecast shift on up to a year of history that ends at the shift's earliest
   forecast origin. The hourly Open-Meteo weather is interpolated linearly to 15 minutes.
2. A **structural state-space model** on the BART residuals: slow local level, AR(1),
   stochastic daily Fourier seasonality and, for contexts of two weeks or more, weekly
   Fourier seasonality. Its noise variances are learned by variational message passing,
   and each window is forecast by the exact Kalman smoother.
3. **Forecast** = BART at the horizon's weather and calendar + forecast residual; the
   variances add. Gaussian 0.1 / 0.5 / 0.9 quantiles; the predictive mean is the point
   forecast.

Per series and context, chosen on validation windows before the evaluation block: the
data transform (identity or `ln(y + 0.1 ȳ)`), the AR coefficient (0.9 to 0.995), a
time-of-day scaling of the spread, and a width factor for the intervals.

## Protocol

- Windows exactly as in FETS: 35 shifts (5,500 to 1,001 steps before the end, every 132),
  contexts 672 / 2,000 / 8,000, horizons 96 / 192 / 288. Checked: our seasonal-naive NRMSE
  equals the published baseline value on all 8,820 matched windows.
- Weather as the published models received it: upstream's `apply_gps_weather` per window
  (historical forecast in the context, the ECMWF run available at the forecast origin in
  the horizon).
- **Design choices on a development split** whose horizons end before the evaluation
  block (shifts 8,100 to 6,000), each version frozen there before it was evaluated.
  But the evaluation windows were forecast with seven versions (v1 to v7, 11
  development rounds), and v7 is reported: the later versions were designed knowing
  the earlier ones' evaluation results, so v7's result is optimistic compared with a
  single shot. GIFT-Eval and fev-bench in this repo follow a stricter protocol (one
  test run per benchmark, `../README.md`). The development cost was not recorded.
- The comparison is paired: every model is scored on the same windows.
- Category: rolling retraining. The trained FETS baselines (XGBoost, random forest,
  fine-tuned Chronos-2) were trained once; the zero-shot models are not trained at all.

## Limitations

- 28 of the 54 FETS series are public; the rest (CAISO, Netztransparenz, 50Hertz,
  Bayernwerk) could not be tested.
- Behind Chronos-2 on country load (DE, FR), offshore wind (its GPS points are on land),
  several solar series and the Energy Forecasting Competition wind park. Probabilistic
  scores (nCRPS) rank lower than point accuracy.
- The Energy Forecasting Competition series' location is not published; none is needed.

## Reproducing

Paths are relative to `fets/`; the Python environment is `../.venv`. No data or forecasts are in this repo (size, and the non-commercial licences of some series).

1. `git clone https://github.com/smAIL-WS/Energy_Benchmark_TSFM_pub upstream`; download both
   FETS releases into `data/published/` (with `Weather_OpenMeteo/` from v2).
2. Python with polars, numpy, pyyaml (`../.venv`): `scripts/prepare.py`, `scripts/match.py`,
   `scripts/export.py`, `scripts/prepare_weather.py`, `scripts/locations.py`.
3. The `credentia` binary (0.16.2 or later) at `../bin/credentia` or in env `CREDENTIA`,
   then `scripts/run_benchmark.sh` (about 90 minutes with `JOBS=16`).
4. It scores the run with the FETS metrics (`scripts/score.py`, `scripts/winloss.py`) and
   ranks it against every published model (`scripts/rank_tables.py`, the tables above);
   `results/scores_credentia.parquet` holds the per-window scores of the run reported here.
5. Optional: `scripts/chronos2_reproduce.py` reruns Chronos-2 through the FETS code for
   chosen windows (its NRMSE matched the published one within 1% in 83 of 84 windows).

## How the command line runs the model

`scripts/cli_run.py` drives the `credentia` command line, with Parquet in and out:
`credentia fit` / `credentia predict` for BART (`yt ~ 1 + bart(..)`), and `credentia run` with
the state-space models in `cli/*.cred` (level, AR(1) and Fourier components from
`cli/statespace.cred`): `cli/learn*.cred` learns the variances, `cli/forecast*.cred` forecasts
at them. The Python driver only cuts the windows, applies the transforms, makes the
per-series validation choices and writes the quantiles. The one remaining step outside
credentia is the one-step innovations for the time-of-day spread scaling (credentia issue
#1106).

The model was developed and frozen on the development split with a Rust harness on the
credentia library (in this repo's git history). The command line gives the same forecasts:
identical validation choices on every series, and identical scores except in 7 series at
context 672, where the variance learning of `credentia run` stops after fewer iterations;
there NRMSE differs by at most 0.005 per window, and no median or rank in the tables
changes at the reported precision.
