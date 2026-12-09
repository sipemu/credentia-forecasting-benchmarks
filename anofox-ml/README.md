# anofox_ml: one global LightGBM per panel

A second model on the repo's benchmarks, under the same protocol as credentia: a global direct
multi-horizon LightGBM, in the style of a production demand-forecasting pipeline, built
entirely in DuckDB with the anofox_ml DuckDB extension
(0.5.0; features with anofox_forecast's `ts_features_agg`). One model per fev-bench task,
GIFT-Eval configuration and FETS horizon; no pretraining, CPU only. The other models' scores
are the benchmarks' published ones, as for credentia.

| Benchmark | anofox_ml | credentia | Position (anofox_ml / credentia) |
|---|---|---|---|
| [fev-bench](#fev-bench) (100 tasks) | SQL skill 14.4%, win rate 19.4% | 30.4%, 22.7% | **52** / 47 of 60 (SQL win rate) |
| [GIFT-Eval](#gift-eval) (97 configurations) | MASE 1.039, CRPS 0.622 (relative to the seasonal naive) | 0.835, 0.593 | **151** / 145 of 179 (mean CRPS rank) |
| [FETS](#fets) (28 series, 8,820 windows) | NRMSE 0.554, nCRPS 0.672 (medians), mean rank 7.17 | 0.425, 0.483, 5.00 | **11** / 2 of 11 (all series); **16** / 2 of 18 (series with weather) |

On all three benchmarks the global LightGBM ranks below credentia and close to the classical
statistical baselines: one place ahead of AutoARIMA on fev-bench by SQL win rate (behind it
by skill score, 14.4% vs 21.3%), ahead of the seasonal
naive and AutoARIMA / AutoETS / AutoTheta on GIFT-Eval (CRPS), last of the models with results
on every FETS series. Its point forecasts are the weak part (GIFT-Eval MASE above the seasonal
naive's; fev-bench MASE skill 3.1%); its split-conformal bands keep the probabilistic scores
near credentia's on GIFT-Eval. Every result is a single test run of choices frozen on
validation windows (FETS included, unlike credentia's FETS result).

## The model

Per panel (all series of a task or configuration):

1. **Rows** (`sql/features.sql`): one per series, origin T and horizon h. Training origins lie
   before the split's first window cutoff, their targets at or before it; the forecast rows are
   each window's cutoff with h = 1..H. Every feature reads positions <= T only (SQL guards stop
   the run otherwise). Target y(T+h) / s, loss weight s, s = mean |y| over the last w_long
   steps (w_long = max(3 period, 24), at most 2,000; floor: the series' mean |y|, else 1).
2. **Feature groups** (period p from the benchmark: GIFT credentia's table, fev the task's
   seasonality, FETS rows per day):
   - base: h, ln s, y(T) / s (always kept)
   - lags: y(T-1..T-K) / s, K = max(6, min(p, 24))
   - roll: means over 3, w_mid = max(p, 6) and w_long steps; sd, min, max over w_mid
   - seas: the same position one and two periods before the target (always <= T) and the mean
     of the last four such positions
   - int: zero share and missing share over w_long, steps since the last nonzero value, age
   - trend: slopes over w_mid and w_long, the last w_mid mean over the previous one, slope x h
   - cal: the target's time of day, weekday, day of month, month, day of year
   - cov: known covariates at the target time (fev's numeric `known_dynamic_columns`; FETS
     weather and holiday flag)
   - tsf: 18 `ts_features_agg` features of the scaled last min(max(2p, 32), 256) steps
3. **Fit** (`sql/train.sql`, `scripts/mlcore.py`): `ml_fit_agg('LgbmRegressor', y/s, x, params, s)`,
   learning rate 0.05, 63 leaves; L2, or Tweedie (power 1.2) where all training targets are
   >= 0 with at least 10% zeros (a fixed rule). Tree count by an inner validation: a model on
   the rows whose target lies at least H steps before the cutoff predicts the calibration rows
   (origins in [c - H, c)) with `ml_staged_predict`; the count with the lowest loss of the fit's
   own objective (250 trees, refitted with 500 when the best count is above 150). Final fit
   on all rows with that count.
4. **Quantiles** (0.1 .. 0.9): split-conformal. The inner model's residuals on the calibration
   rows, divided by d (the series' mean absolute seasonal difference over w_long, scaled; else
   the first difference; at least 0.01), their quantiles per horizon bucket (8 buckets), centred
   on their median; forecast = s (prediction + d quantile), clipped at 0 for non-negative
   panels. The median is the point forecast.

Sizes (fixed before any run): at most ~150,000 sampled training rows plus ~50,000 calibration
rows per panel (deterministic hash of series, origin, horizon), at most 64 sampled horizons per
training origin (every horizon at forecast time), training history at most 10 million rows
per panel (binds only for fev's m5_1D), forecast contexts cut to their last 1,100 or more
steps (the features read fewer).

## Protocol

As credentia's (`../README.md`): the benchmarks' own windows, metrics and aggregation; choices
on the validation windows only (GIFT-Eval: the 30 sampled validation windows per configuration
of `gift-eval/scripts/gift.py`; fev-bench: `fev-bench/scripts/run.py validation_task`; FETS:
its development split, shifts 8100 to 6000); one feature set per benchmark by backward group
elimination on the validation aggregate (the geometric mean over tasks or configurations of
the error relative to the seasonal naive); frozen and committed before one test run; the other
models' published scores.

Development changes found on validation windows before any search (`../ledger/iterations.md`,
"anofox_ml"): the band centred on the model (not shifted by the calibration median), the tree
count chosen by the fit's own loss (the template-style MAE picked 10 trees on M5), the band
unit's fallback (a 1e-3 floor had inflated the bands a thousandfold on short or gappy
contexts), 18 instead of 116 ts_features (fit time grows with the feature count), and checks
that kept the defaults: 64 horizons per origin (8: worse), loss weight s (1: worse), band unit
d (s: worse). On FETS, the series' index as a covariate (chosen on the development split).

## Results

### fev-bench

Frozen groups (`fev-bench/frozen_choices.json`, search `fev-bench/search_log.csv`): base,
lags, seas, int, trend, cal, cov (tsf dropped in round 1, roll in round 2; validation SQL /
naive 0.825, credentia's validation 0.665). Test run once, scored by fev, leaderboard by the
fev repo's code with credentia and anofox_ml added (`../fev-bench/scripts/leaderboard.py
--extra`):

| Position | Model | Win rate (%) | Skill score (%) |
|---|---|---|---|
| 24 | Chronos-2 | 58.7 | 47.3 |
| 45 | Chronos-Bolt | 32.8 | 38.9 |
| 46 | TFT | 25.1 | 32.2 |
| 47 | credentia | 22.7 | 30.4 |
| 48 | Stat. Ensemble | 21.6 | 20.7 |
| 50 | PatchTST | 20.9 | 30.1 |
| **52** | **anofox_ml** | **19.4** | **14.4** |
| 53 | AutoARIMA | 18.0 | 21.3 |
| 58 | Seasonal Naive | 7.7 | 0.0 |

(60 models; with anofox_ml added credentia's win rate and the positions below 52 shift by one
against `../fev-bench/README.md`.) MASE: 52nd, skill 3.1% (credentia 51st, 17.3%). The 30 tasks
with known covariates: 47th, skill 20.6% (credentia 43rd, 35.0%; Chronos-2 48.8%).
Per task (`fev-bench/ranks_by_task.csv`, `scripts/fev_compare.py`): geometric mean of SQL
relative to the seasonal naive 0.863 (credentia 0.696); better than credentia on 34 of 100
tasks. By seasonality: tasks with period 1 (weekly, yearly, macro, epidemic; 29 tasks) 1.339
(credentia 0.741), period 2-7 0.767 (0.706), 8-24 0.704 (0.674), above 24 0.708 (0.663). Best:
uk_covid_nation_1W/new 1st of 60, hospital 11th, epf_pjm 15th, m5_1M 23rd.

### GIFT-Eval

Frozen groups (`gift-eval/frozen_choices.json`): base, lags, roll, seas, trend, cal, tsf (int
dropped; validation CRPS / naive 0.698, MASE / naive 1.019; credentia's validation 0.626 /
0.828). Test run once on the 371,330 windows (`gift-eval/test_scores.csv`); leaderboard by
`../gift-eval/scripts/leaderboard.py --extra` (`gift-eval/leaderboard.csv`):

| Position | Model | MASE | CRPS |
|---|---|---|---|
| 88 | Chronos-2 | 0.698 | 0.485 |
| 144 | PatchTST | 0.849 | 0.587 |
| 145 | credentia | 0.835 | 0.593 |
| 146 | TFT | 0.915 | 0.605 |
| **151** | **anofox_ml** | **1.039** | **0.622** |
| 168 | AutoARIMA | 1.074 | 0.912 |
| 174 | Seasonal Naive | 1.000 | 1.000 |

By term and domain (geometric means relative to the seasonal naive, `gift-eval/ranks_by_config.csv`):

| | configurations | CRPS anofox_ml | CRPS credentia | CRPS Chronos-2 | MASE anofox_ml | MASE credentia |
|---|---|---|---|---|---|---|
| short | 55 | 0.647 | 0.615 | 0.496 | 0.966 | 0.812 |
| medium | 21 | 0.603 | 0.564 | 0.471 | 0.991 | 0.842 |
| long | 21 | 0.578 | 0.567 | 0.472 | 1.316 | 0.892 |
| Energy | 32 | 0.747 | 0.720 | 0.585 | 0.972 | 0.972 |
| Web/CloudOps | 20 | 0.661 | 0.578 | 0.469 | 1.964 | 0.805 |
| Nature | 15 | 0.462 | 0.417 | 0.340 | 0.989 | 0.817 |
| Transport | 15 | 0.536 | 0.540 | 0.451 | 0.700 | 0.697 |
| Econ/Fin | 6 | 0.847 | 0.839 | 0.735 | 1.025 | 0.909 |
| Healthcare | 5 | 0.490 | 0.618 | 0.423 | 0.579 | 0.688 |
| Sales | 4 | 0.482 | 0.432 | 0.412 | 0.821 | 0.708 |

Better than credentia by CRPS in 35 of 97 configurations; best ranks us_births/D/short 22nd,
bitbrains_fast_storage/H/short 25th, m4_yearly 38th. Worse than the naive by CRPS in 7
(the bizitobs 10-second configurations 1.03-1.21, ett2/W, us_births/M, m4_hourly).

### FETS

Frozen on the development split (`fets/frozen_choices.json`): one model per horizon over the 30
series with the series' index, the weather and the holiday flag as covariates; groups base,
lags, roll, seas, trend, cal, cov, tsf (int dropped; development NRMSE / naive 0.718). The 8,820
evaluation windows forecast once (`scripts/fets_run.py --split eval`), scored by
`../fets/scripts/score.py` and `rank_tables.py` (`fets/rank_table_*.csv`, `fets/eval_scores.csv`):

| | Median NRMSE | Median nCRPS | Mean rank | Position |
|---|---|---|---|---|
| All 28 series (11 models) | 0.554 | 0.672 | 7.17 | 11 of 11 (Chronos-2 0.410 / 4.50; credentia 0.425 / 5.00) |
| 17 series with weather (18 models) | 0.479 | 0.702 | 11.33 | 16 of 18 (ahead of both random forests; XGBoost 0.480 / 10.36) |

Far behind credentia on the weather-driven series (DE wind onshore median NRMSE 0.46 vs 0.23,
PV Hong Kong 0.80 vs 0.27, DE solar 0.30 vs 0.23); about level on DE offshore wind and the
charging stations; ahead on DK solar (0.60 vs 0.76). The intervals cover 81% (0.1-0.9 nominal
80%), but nCRPS is relative to a naive with sharp days, where wide pooled bands lose.

## Costs

Measured by `../ledger/run.py` (rows `aml-*` of `../ledger/runs.csv`):

| | fev-bench | GIFT-Eval | FETS |
|---|---|---|---|
| Development runs (of which stopped) | 13 (1) | 6 | 5 |
| CPU time, development | 45.3 h | 27.0 h | 3.7 h |
| CPU time, test run | 1.9 h | 4.0 h | 0.3 h |
| Wall time, development | 5.0 h | 2.7 h | 0.5 h |
| Wall time, test run | 13 min | 30 min | 3 min |

The test runs are cheap next to credentia's (fev-bench 42.9, GIFT-Eval 107.1 CPU-hours): one
fit per panel instead of one model per series and window. Development is dominated by the
feature-group search (one fit per candidate, panel and round). One development row is
estimated (a run stopped together with its ledger wrapper; CPU from its workers). LLM tokens
were not counted separately for this model.

## Limitations

**Why its fev-bench skill score is low despite a higher win rate than fev's own LightGBM
and CatBoost baselines** (`fev-bench/ranks_by_task.csv`): it is worse than the seasonal
naive on 23 of the 100 tasks, and a few of those fail badly, which the geometric mean
behind the skill score punishes.

| Task | SQL / seasonal naive | credentia | Likely cause |
|---|---|---|---|
| rossmann_1W | 224 | 0.58 | short weekly panel, no room for the inner validation: fallback tree count and too-narrow in-sample bands |
| uk_covid_nation_1D/cumulative | 16.3 | 0.89 | cumulative, trending counts beyond the training range of y / s |
| jena_weather_1D | 5.1 | 0.74 | period 1, multivariate weather targets |
| redset_15T | 3.6 | 0.93 | bursty high-frequency series |
| ecdc_ili, uk_covid_*_1W/cumulative, world_co2_emissions | 1.7-2.3 | 0.79-1.01 | trends and epidemic waves |

rossmann_1W alone moves the geometric mean over all tasks from 0.816 to 0.863 (relative to
the seasonal naive). By seasonality: the 29 tasks with period 1 (weekly, yearly, macro,
epidemic data) average 1.34x the naive, the other 71 tasks 0.72x.

- **Trend and level shifts**: the trees predict y / s within the range seen in training;
  trending series (cumulative counts, macro data, the fev tasks with period 1) are far worse
  than the naive (fev-bench: 1.34x the naive on those 29 tasks).
- **Short panels**: where the history before the cutoff has no room for an inner validation
  (fewer than 50 rows), 100 trees and in-sample residuals for the band (too narrow).
- **Missing values at the end of a context**: the forecast origin is the last observed step,
  and the horizon is counted from there, not from the window's cutoff; such windows are
  forecast misaligned (validation and test alike). Windows without any observed value in the
  context tail the features read (at least the last 1,100 steps) take the seasonal naive:
  2,058 of GIFT-Eval's 371,330 windows (kdd_cup, bitbrains), 232 of fev-bench's series-windows
  (230 of them gvar).
- **Run to run**: anofox_ml's LightGBM is not bit-identical across runs with several threads
  (a repeated validation fit of m4_hourly: CRPS 0.0450 vs 0.0469).
- **One feature set per benchmark**, chosen on the validation aggregate; no per-task choices
  and fixed hyperparameters (learning rate, leaves), as specified.

## Layout and reproducing

```
sql/features.sql, sql/train.sql   the pipeline (DuckDB, anofox_ml, anofox_forecast)
scripts/mlcore.py                 panel -> features -> fit -> quantiles
scripts/fev_run.py, gift_run.py, fets_run.py   benchmark drivers (validation search, test)
scripts/fev.sh, gift.sh, fets.sh  the same, wrapped by ../ledger/run.py
scripts/search.py                 the search aggregate; fev_compare.py, gift_compare.py analyses
<benchmark>/frozen_choices.json, search_log.csv, validation_results.csv, test results
```

DuckDB 1.5.6 with anofox_ml 0.5.0, anofox_forecast and anofox_statistics in `.duckdb_ext/`
(not committed); Python through `uv run --python ../.venv-fev/bin/python --with duckdb==1.5.6`
(likewise `.venv-gift`, `.venv`). For example:

```
scripts/fev.sh test "fev test" --split test --name test --choices anofox-ml/fev-bench/frozen_choices.json
scripts/gift.sh test "GIFT test" --split test --name test --choices anofox-ml/gift-eval/frozen_choices.json
ANOFOX_FETS_ID=1 scripts/fets.sh test "FETS eval" --split eval --name eval --choices anofox-ml/fets/frozen_choices.json
```
