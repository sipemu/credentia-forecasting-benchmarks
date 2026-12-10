# Development iterations

Every run on validation windows (never test windows) is one row of `runs.csv`
(wall and CPU time). The tokens are `tokens.py`'s count. Each iteration below
states what changed, why, and what the validation said.

## GIFT-Eval

Validation: the last min(5, test windows) windows of h steps before each
configuration's first test window; a fixed random sample of at most 100 of
them per configuration (seed 0). Aggregate: geometric mean over the 97
configurations of MASE and CRPS relative to the seasonal naive on the same
windows (lower is better).

### Iteration 1: baseline (`--models auto`, stacking, 1 backtest origin, context 2000)

AutoETS + AutoARIMA (credentia's exact-likelihood ports), period from the
frequency (H 24, 15T 96, 5T 288, D 7, W 52, M 12, Q 4). Stopped after 8 of 97
configurations: `report` runs its series serially (`--threads` has no effect
in 0.16.2; the driver now splits each configuration across 16 processes),
and at period 96 a window of 2,000 points costs ~16 CPU-seconds, too slow for
the 371k test windows (bitbrains 5T alone: 45k windows at period 288).

| config | windows | MASE / snaive | CRPS / snaive |
|---|---|---|---|
| m4_yearly/A/short | 100 | 0.761 | 0.748 |
| m4_quarterly/Q/short | 100 | 0.867 | 0.827 |
| m4_monthly/M/short | 100 | 0.692 | 0.674 |
| m4_weekly/W/short | 100 | 0.737 | 0.668 |
| m4_daily/D/short | 100 | 0.964 | 0.919 |
| m4_hourly/H/short | 100 | 0.834 | 0.692 |
| electricity/15T/short | 100 | 0.979 | 0.906 |

Decision: from iteration 2 on, 30 validation windows per configuration
(seed 0) and a compute budget for the final run (~1 CPU-second per window
on average); speed is a criterion alongside accuracy.

### Iteration 2: level + Fourier `.cred` only

`common/models/level_fourier.cred` (level + 6 harmonics of the period), ~80x
faster than `auto` at period 96. Stopped after 13 configurations (a window
with an all-missing context; now a flat fallback for contexts with < 3
observed values): good on M4 (CRPS / snaive 0.64-0.86), but intervals far too
wide over long horizons (electricity 15T/long CRPS 3.5x the naive): a random
walk level's variance grows without bound.

### Iteration 3: level vs AR(1) + Fourier (5 configurations; not wrapped, CPU estimated)

`ar_fourier.cred` (level + AR(1), phi 0.95, + Fourier, the FETS state space)
fixes the long horizons: electricity 15T/long CRPS 3.52 -> 0.95, H/long 1.77
-> 0.89. Stacking both candidates is worse than ar_fourier alone at 15T/long.

### Iteration 4: harmonics 6 vs 12, weekly Fourier (6 sub-daily configurations)

12 harmonics: mixed (better at 15T/long, worse at H/short), 3-17x slower:
keep 6. Weekly term: see below.

### Iteration 5: the FETS model (BART + state space), smoke test

The user asked for models like the FETS ones: `common/bartss.py` and
`gift-eval/scripts/run_bss.py`: BART on calendar features per series (fitted
before the split's first window), the AR(1) + Fourier state space on its
residuals, per configuration the choice of BART on/off, transform
(identity/log) and width factor kappa on the validation windows. Smoke test
(8 windows): electricity/H CRPS 0.059 -> 0.049 with BART (kappa 1).

Iteration 4, weekly term: `ar_fourier_weekly.cred` (+ weekly Fourier, 4
harmonics) worse on m4_hourly (MASE / snaive 1.21 vs 1.10) and 60x slower;
stopped after one configuration, dropped.

### Iteration 6: the FETS model on all 97 configurations (30 windows each)

Geometric mean over configurations, relative to the seasonal naive on the
same validation windows (choices selected on these windows, so optimistic):
MASE 0.940, CRPS 0.715. BART chosen in 31 configurations, the log transform in
35. At kappa 1 BART on vs off is even overall (CRPS 0.843 vs 0.840 over 95
configurations): it helps in some configurations and hurts in others, so the
per-configuration choice matters. Failures: the six bizitobs 10-second
configurations (3-20x the naive), traced to the period: 10S was missing from
the period table and fell back to 1 (no seasonality).

### Iteration 7: 10-second configurations with the period from gluonts (360)

Frequencies missing from the period table now take gluonts' seasonality (the
seasonal naive's). The six configurations: CRPS / snaive 2.8-9.8 -> 0.66-0.86.
Merged into iteration 6: MASE 0.828, CRPS 0.627. Also: the composed quantiles
are clipped to 10x the context's largest |y| (a log back-transform overflowed
to 1e46 in one unchosen candidate); applies from the fev-bench run on.

## fev-bench

Validation: per task min(3, test windows) windows of the same task moved back
so that the last horizon ends at the first test cutoff (`run.py
validation_task`; checked for all 100 tasks by `check.py`). Aggregate:
geometric mean over tasks of SQL relative to the seasonal naive on the same
windows.

### Iteration 1: the FETS model, smoke test (2 tasks)

proenfo_gfc12 SQL 0.93 (seasonal naive 1.52; `--models auto` 1.22 in an
earlier smoke test), ETT_1D 0.96 (naive 1.21).

### Iteration 2: the FETS model on all 100 tasks

BART on calendar features and the task's numeric known covariates, the AR(1)
+ Fourier state space on its residuals, per task the choice of BART,
transform and kappa by SQL.

Iteration 2 ran 4.4 hours on 16 processes plus restarts. Interruptions, each a
driver fix, none a model change: covariate names with spaces (safe names
x0, x1, ..); rossmann_1W too short for validation windows before the test
windows (fewer validation windows, else a fixed default choice); an
out-of-memory kill on M5 (30k series: `report` keeps every series' outputs,
so at most 250 series per call now) and 104 GB of BART state files (deleted
after each fit now); quarterly/yearly tasks without covariates (no BART);
mixed-width rows in summaries.csv (the per-candidate diagnostic columns of
the first 20 tasks are lost; their scores and choices are intact).

Result: geometric mean over 91 tasks with a validation SQL: SQL / snaive
0.672, MASE 0.816; 9 tasks worse than the naive (solar_with_weather_1H,
redset_5T, boomlet_285, ...). The 29 tasks with known covariates: 0.566, BART
(with the covariates) chosen in 15. Nine tasks had no SQL on any candidate
(validation contexts shorter than SQL's seasonal scale: favorita_*_1M,
hospital, ...), so their choice was arbitrary; kappa at the grid's edge in
37 tasks (0.5 in 27, 1.6 in 10).

### Iteration 3: kappa grid 0.2-2.0, WQL where SQL is undefined (37 tasks)

GIFT-Eval iteration 8 does the same for its 28 configurations with kappa at
the edge (26 at 0.5).

Result: on the 28 rerun tasks with a validation SQL, SQL / snaive 0.770 ->
0.746; all 100 tasks merged: 0.665 over the 91 with a SQL (0.672 before).
9 tasks chosen by WQL. 12 tasks at the new grid's edges (0.2: 6, 2.0: 6);
the gain is small, so no further widening. **fev-bench frozen**:
`fev-bench/runs/validation_choices.json` (per task: BART, transform, kappa).

### GIFT-Eval iteration 8: kappa grid 0.2-2.0 (28 configurations at the old edge)

CRPS / snaive on these 0.651 -> 0.648, MASE unchanged; merged over 97
configurations: MASE 0.828, CRPS 0.626. **GIFT-Eval frozen**:
`gift-eval/runs/validation_choices.json`.

## Frozen; the single test runs

Both models frozen at the commit that adds this line; the test windows are
forecast once by `run_bss.py --split test --choices runs/validation_choices.json`.

GIFT-Eval test run, interruption: after 12 of 97 configurations
(electricity/D/short) credentia stopped on a window whose context had 17
observed values, all in its last h steps: the one-origin backtest refits on
the data before them and found none. The fallback rule (fewer than 3 observed
values: no credentia, the observed values' mean with normal quantiles of
their spread) now counts only values before the backtest origin. It changes
no window that ran before (all such windows made credentia stop) and uses no
test score. The 12 finished configurations are kept as they were; the run
resumed at configuration 13 (8 processes, the fev-bench test run alongside).

## Test results (single shot)

- GIFT-Eval: position 145 of 178 (mean CRPS rank), MASE 0.835 and CRPS 0.593
  relative to the seasonal naive (validation: MASE 0.828; CRPS not comparable,
  validation's reference was a point naive). 107.1 CPU-hours.
- fev-bench: position 47 of 59 by win rate on SQL, skill score 30.4%
  (validation predicted about 33%); on the 30 tasks with covariates 42 of 59,
  skill 35.0%. 42.9 CPU-hours.

# anofox_ml

A second model, run under the same protocol: one global LightGBM per fev-bench task, GIFT-Eval
configuration and FETS horizon, built with the anofox_ml DuckDB extension
(`anofox-ml/`, its README has the method). Its runs are the rows of `runs.csv` with
iteration `aml-*`. Development on the validation windows (FETS: its development split) only;
the feature groups are chosen by backward elimination on the benchmark's validation aggregate,
frozen in `anofox-ml/<benchmark>/frozen_choices.json`, then one test run.

### aml-0: smoke tests (fev 5 tasks, GIFT 2 configurations, FETS h = 96)

Pipeline checks. Fixes made there, before any search: SQL keyword clash (`target`), the band's
median shift (the conformal median of the last H steps before the cutoff moved ETT_1D's
forecasts by a level change: the band is now centred on the model's prediction), the tree count
chosen by the fit's own loss (the template's MAE picked 10 trees on M5, where MAE favours zero
forecasts), 18 of the 116 ts_features (the template's list; anofox_ml's tree time grows with
the feature count: 116 made a fit 4x slower), the inner model fitted with 250 trees and refitted
with 500 only when the best count is above 150, and a fallback for series too short for an
inner validation (100 trees, in-sample band). FETS smoke: far behind credentia on the
weather-driven series (wind onshore NRMSE 0.60 vs 0.22 on the same development windows);
to be looked at on FETS' development split.

### aml-1b: horizons per training origin (8 fev tasks, all groups)

Each training origin contributes at most 64 sampled horizons (all at forecast time). With 8
horizons per origin (8x more origins in the same row budget) the validation SQL / naive was
worse (geometric mean 0.769 vs 0.662; redset_15T 6.05 vs 1.94): 64 kept.

### aml-1: search round 1 (all groups, and each of the 8 removable groups dropped; 100 tasks)

Geometric mean over the 100 tasks of SQL / seasonal naive (WQL where SQL is undefined on the
validation windows): 1.005 with all groups, 1.007 to 1.061 with one dropped. The aggregate was
driven by a band failure, not by the features: tasks scored far worse than the naive on SQL
but not on MASE (uci_air_quality_1H SQL ratio 31.8 with MASE ratio 0.70; SZ_TAXI_1H 14.6 vs
0.88; hospital, australian_tourism, favorita_stores_1M 11-15). The band's unit d (mean absolute
seasonal difference, scaled) fell back to 1e-3 where the context was too short for a seasonal
difference or had gaps, which inflated the normalised calibration residuals a thousandfold.
Round 1 discarded.

### aml-2: band unit and loss weight (all groups, 100 tasks each)

- d with a fallback (|first difference|, else 0.1 of the level) and a floor of 0.01: 0.845.
- residuals in units of s instead (the template's band): 0.909. d kept (better on 67 of 100).
- loss weight 1 instead of s: 1.133 (MASE 1.264 vs 0.951). The template's weight s kept.

### aml-3 to aml-5: fev-bench backward elimination (run `s2`, 100 tasks each)

Criterion: geometric mean over the 100 tasks of SQL / seasonal naive on the validation windows
(WQL where SQL is undefined). Round 1 (from all nine groups, 0.845): dropping tsf 0.840, the
others 0.845-0.890. Round 2 (without tsf): dropping roll 0.825, the others 0.840-0.882.
Round 3 (without tsf and roll): no removal improves (lags 0.827, seas 0.865, int 0.840,
trend 0.861, cal 0.861, cov 0.903). **fev-bench frozen**: groups base, lags, seas, int, trend,
cal, cov (`anofox-ml/fev-bench/frozen_choices.json`, `search_log.csv`); validation SQL / naive
0.825, MASE / naive 0.917 (credentia's validation: 0.665). The test windows are forecast once
by `fev_run.py --split test --choices anofox-ml/fev-bench/frozen_choices.json`.

### fev-bench test run (single shot, aml-test)

The frozen groups on the 100 tasks' test windows, once (no failure, no restart): 12.8 minutes
wall, 1.9 CPU-hours. Position 52 of 60 by SQL win rate (19.4%), skill score 14.4%
(credentia 47th, 30.4%); MASE: 52nd, skill 3.1%. On the 30 covariate tasks 47th, skill 20.6%
(credentia 35.0%). Validation predicted a skill of about 17% (SQL / naive 0.825).
`anofox-ml/fev-bench/test_summaries.csv`, `leaderboard_*.csv`, `ranks_by_task.csv`.

### aml-g1, aml-g2...: GIFT-Eval backward elimination (run `s1`, 97 configurations x 30 windows)

Criterion: geometric mean over the 97 configurations of CRPS / seasonal naive (the point naive
of `gift.py`, as credentia's validation). The cov group is empty on GIFT-Eval (no covariates).
Round 1 (all groups 0.6990, MASE / naive 1.001): dropping int 0.6983, trend 0.6993,
roll 0.7047, lags 0.7051, tsf 0.7072, cal 0.7164, seas 0.7906 (cov: the same as all groups);
int dropped.
Round 2 (without int, 0.6983): dropping trend 0.6991, roll 0.6999, lags 0.7025, tsf 0.7079,
cal 0.7193, seas 0.7966: no removal improves. **GIFT-Eval frozen**: groups base, lags, roll,
seas, trend, cal, tsf (`anofox-ml/gift-eval/frozen_choices.json`); validation CRPS / naive
0.698, MASE / naive 1.019 (credentia's validation: 0.626 / 0.828). The point forecasts are no
better than the seasonal naive on the validation windows; the CRPS gain is the bands'.

### GIFT-Eval test run (single shot, aml-gtest)

The frozen groups on the 97 configurations' 371,330 test windows, once (no failure, no restart):
30 minutes wall, 4.0 CPU-hours. Position 151 of 179 by mean CRPS rank; MASE 1.039, CRPS 0.622
relative to the seasonal naive (credentia 145th, 0.835 / 0.593). 2,058 windows (0.6%; kdd_cup
and bitbrains) had no observed value in the context tail the features read (at least the last
1,100 steps) and took the seasonal naive (the driver's fill; fev-bench: 232 series-windows, 230
of them gvar); the results CSV's per-configuration window count was written for the first
forecast batch only and is corrected from the official counts (`windows_first_batch` keeps it).

### aml-f1 to aml-f3: FETS development split (shifts 8100, 7400, 6700, 6000)

One model per horizon over the 30 exported series (development: training history before
each series' first development origin, hourly historical-forecast weather in context and
horizon). Criterion: geometric mean over the 1,008 development windows of the 28 scored series
of NRMSE / seasonal naive NRMSE (FETS ranks by NRMSE). With all groups 0.769; the series'
index as one more covariate (the 30 series are unrelated, without it a tree cannot tell them
apart) 0.734, kept. Backward elimination: round 1 dropped int (0.718; the others 0.723-0.829),
round 2 no removal improves (lags 0.723, roll 0.724, trend 0.741, cal 0.763, ...).
**FETS frozen**: groups base, lags, roll, seas, trend, cal, cov (weather, holiday flag, series
index), tsf (`anofox-ml/fets/frozen_choices.json`). Unlike credentia's FETS result, the
evaluation windows are forecast once.

### FETS evaluation run (single shot, aml-ftest)

The frozen groups on the 35 evaluation shifts x 9 settings x 30 series, once: 3 minutes wall,
0.3 CPU-hours. All 28 series: median NRMSE 0.554, nCRPS 0.672, mean rank 7.17, last of the 11
models with results on every series (credentia 2nd, 0.425 / 0.483 / 5.00); the 17 series with
weather: 16th of 18. `anofox-ml/fets/rank_table_*.csv`, `eval_scores.csv`.

# anofox_ml v2

Developed after v1's test results were known (trends, short panels, the band and origin
defects); every v2 choice is made on the validation windows (FETS: the development split) and
frozen in `anofox-ml/<benchmark>/frozen_choices_v2.json` before one new test run per benchmark.
v1's results stay as they are. Runs: rows `v2-*` of `runs.csv`.

### v2-0: smoke (6 fev tasks)

New options: targets relative to the seasonal naive's, the last value's or a drift forecast;
extra features (x2, covd); the forecast origin at the window's cutoff (v1 used the last observed
step; gvar's empty contexts now get a forecast). uk_covid_nation_1D/cumulative stays far worse
than the naive with any target (SQL / naive 8.0-10.0): its MASE scale is tiny next to the
growth the trees extrapolate.

### v2-1: fev round A (100 tasks, 6 candidates)

Geometric mean of SQL / naive (validation): v1's groups 0.825 (with the origin fix); + x2, covd
0.822; snaive target + x2 0.821; drift target 0.999; learning rate 0.03, 31 leaves, min 50
rows per leaf, 80% features, up to 1,000 trees: 0.824 (level) / 0.828 (snaive). The model
changes move the aggregate little; the losses sit in ~20 tasks far worse than the naive
(uk_covid, redset, rossmann_1W, favorita_1M, ...). On these windows, falling back to the
seasonal naive where the model is worse would give 0.70-0.71 (optimistic: chosen and scored on
the same windows).

### v2-2: fev round B (400,000 + 100,000 training rows; blends with the seasonal naive)

More rows help a little: level target + x2 0.817 (0.822 with 150,000 + 50,000), snaive target
0.821. A fixed blend of the model's quantiles with the seasonal naive's: weight 0.75 on the
model 0.804, 0.5 0.833. Per task the best of the weights 1, 0.75, 0.5, 0 would give 0.683 on
the same windows (optimistic); round C scores every window separately to check such choices
by leaving one window out.

### v2-3: fev round C (per-window scores) and the per-task weight; fev-bench v2 frozen

Level target + x2 + covd, 400,000 + 100,000 rows, the model's quantiles mixed with the
seasonal naive's at weights 1, 0.75, 0.5, 0.25, 0, every validation window scored on its own.
Mean over windows of the ratio to the naive (geometric mean over tasks; a different average
than the rounds above): model 0.892, a global weight 0.75 0.859, the per-task best weight
0.707 on the same windows and **0.747 leaving one window out** (chosen on the others), so the
per-task choice holds across windows. Rule: per task the weight with the lowest mean log ratio
over its validation windows; with one or no validation window 0.75. Weights: 1 in 35 tasks,
0.75 in 28, 0.5 in 18, 0.25 in 5, 0 (the seasonal naive) in 14. **fev-bench v2 frozen**
(`anofox-ml/fev-bench/frozen_choices_v2.json`, `mix_v2.json`).

### fev-bench v2 test run (single shot, v2-test)

The frozen v2 on the 100 tasks' test windows, once. One technical interruption: m5_1D's worker
process died without a Python error (four workers in parallel; the pool then waited forever);
the run was stopped, the 99 finished tasks kept, m5_1D run alone (one worker), no change to
the model. 3.5 CPU-hours, 32 minutes wall. SQL skill score 26.7%
(v1 14.4%), win rate 19.7%, position 53 of 61 (v1 52nd; credentia 47th, 30.4%); MASE skill
17.8%, 50th (v1 3.1%; credentia 17.3%). `anofox-ml/fev-bench/test_summaries_v2.csv`,
`leaderboard_*_v2.csv`.

### v2-g1: GIFT-Eval round A; GIFT-Eval v2 frozen

v1's groups + x2, 400,000 + 100,000 rows, the 30 validation windows scored also on 3 folds
(windows i mod 3) to check choices across them; one restart for configurations with fewer than
3 windows (an empty fold made the scoring fail; fixed, no model change). CRPS / naive (MASE /
naive): level target 0.703 (1.063), snaive target 0.696 (0.999; v1 0.698 / 1.019); a fixed
weight 0.75 on the model 0.713 (0.992). Per configuration the weight on the model, chosen on
two folds and scored on the third: 0.707 (fold-mean scale; model alone 0.735, global 0.75
0.742). Rule: the best weight per configuration where it beats 0.75 in every fold, else 0.75.
**GIFT-Eval v2 frozen** (`anofox-ml/gift-eval/frozen_choices_v2.json`, `mix_v2.json`).

### GIFT-Eval v2 test run (single shot, v2-gtest)

The frozen v2 on the 371,330 test windows, once (no failure; no window filled with the naive):
37 minutes wall, 5.3 CPU-hours. Position 159 of 180, MASE 1.023, CRPS 0.638 relative to the
seasonal naive: worse than v1 by CRPS (151st, 0.622) and slightly better by MASE (1.039). The
validation gain (0.698 -> 0.696 for the model, a few percent more from the per-configuration
weights) did not carry over to the test windows. `anofox-ml/gift-eval/test_scores_v2.csv`,
`leaderboard_v2.csv`.

### v2-f1, v2-f2: FETS development split; FETS v2 frozen

NRMSE / naive over the 1,008 development windows (v1 frozen: 0.718): v1's groups with the
origin fix and 400,000 + 100,000 rows 0.706; + x2, covd 0.713; snaive target + x2 0.698;
+ x2 with learning rate 0.03, 31 leaves, at least 50 rows per leaf, 80% of the features per
tree (up to 1,000 trees) **0.693**; the same with the snaive target 0.723; 15 leaves, 100 per
leaf, 60% features 0.707; L1 0.731. No blend with the naive on FETS (not implemented in the
FETS driver). **FETS v2 frozen** (`anofox-ml/fets/frozen_choices_v2.json`).

### FETS v2 evaluation run (single shot, v2-ftest)

The frozen v2 on the 8,820 evaluation windows (30 series forecast), once: 5 minutes wall, 0.7
CPU-hours. All 28 series: median NRMSE 0.524, nCRPS 0.644, mean rank 7.14, 10th of 12 (v1
0.554 / 0.672, 12th in the same table); the 17 series with weather: 0.427 / 0.671, 12th of 19
(v1 17th), ahead of the trained XGBoost and random-forest baselines.

## anofox_ml v2: summary

fev-bench: SQL skill 26.7% (v1 14.4%), MASE skill 17.8% (v1 3.1%), win rate unchanged (53rd
of 61). GIFT-Eval: CRPS 0.638 (v1 0.622), worse; MASE 1.023 (1.039). FETS: better (10th of 12,
12th of 19 with weather). Costs: development 32.7 CPU-hours, test runs 9.6 CPU-hours.

# anofox_ml v3 (GIFT-Eval)

v3, developed after v1's and v2's test results were known; all v3 choices on validation windows
only. 90 sampled validation windows per configuration (gift.py's validation split; all where
fewer), each also scored on 3 folds (window i mod 3) to reject choices that only fit noise.
Aggregate: geometric mean over configurations of CRPS (and MASE) relative to the seasonal naive
(`anofox-ml/scripts/gift_v3_eval.py`, overall, per frequency group, per fold). The search runs
use 150,000 + 50,000 training rows for speed (a first round 1 with 400,000 + 100,000 rows was
stopped after 40 minutes, 5 of 97 configurations: too slow for several rounds); the row count
is a round of its own at the end. Runs `v3-*`.

### v3-1: round 1, targets and objectives (7 candidates, v2's groups + x2)

CRPS / naive (MASE / naive), stable in all 3 folds unless noted: snaive target with L1 0.704
(0.851), with Huber 0.704 (0.888), level (v1's rule: L2, Tweedie on intermittent panels) 0.710
(1.078), snaive L2 0.718 (1.056), last-value target 0.727, level L2 0.735, drift 1.094. Width
factor 0.8 on the quantiles: -0.0003 to -0.003; blends with the naive: worse. Per frequency group:
sub-hourly (36 configurations) level 0.694 vs snaive L1 0.729 (better in all folds); daily (15)
snaive L1 0.601 vs level 0.626; hourly (31) snaive Huber 0.680 / L1 0.681 vs level 0.703;
weekly-monthly (13) snaive L1 0.840 vs level 0.908; quarterly-yearly (2) snaive Huber 0.631.
Next rounds: level target for the sub-hourly group, snaive target + L1 for the rest.

### v3-2: round 2, features and direct quantiles (11 candidates per part)

Not sub-hourly (61 configurations, snaive target + L1; reference 0.689): direct quantile models
for 0.1 / 0.9 instead of the conformal band 0.654 (better in all folds), all 116 ts_features
0.682, without roll 0.685, without x2 0.686, + x3 0.687, without tsf 0.687; without cal 0.713,
without seas 0.761. Sub-hourly (36, level target; reference 0.692): + x3 0.684 (all folds),
without x2 0.687, without roll 0.691; direct quantiles 0.699 and all ts_features 0.702 worse.
Rounds 3-5 run as one chain (`anofox-ml/scripts/gift_v3_search.py`, decisions in
`anofox-ml/gift-eval/v3_search_log.json`): a winner must beat the incumbent in 2 of 3 folds.

### v3-3 to v3-5: rounds 3-5 (chained), calibration; GIFT-Eval v3 frozen

Not sub-hourly (61 configurations; base: snaive target, L1, direct quantiles): round 3 + all
116 ts_features 0.649 (+ x3 0.652, without roll and x2 0.656, reference 0.655); round 4
hyperparameters: learning rate 0.03 / 31 leaves / 50 per leaf / 80% features 0.652, 100 per
leaf / 60% features / L2 regularisation 1 0.656, the default (0.05, 63 leaves) 0.647 kept (a
127-leaf candidate was dropped after 40 minutes: too slow for the budget; the round restarted
without it, finished pairs kept); round 5 400,000 + 100,000 rows 0.648 vs 0.647: the 150,000 +
50,000 rows kept. Width factor on the direct quantiles: 1.1 0.6455 (better in all 3 folds; 0.9
0.651); blends with the naive worse (0.9: 0.656); per-configuration weights left one fold out
0.669 vs 0.673 for the model alone (fold-mean scale): under 1%, and v2's per-configuration
weights did not carry over to the test windows, so none.
Sub-hourly (36; base: level target, + x3): round 3 without x2 0.688 (tie with the reference,
better in 2 folds); round 4 100 per leaf / 60% features / L2 1 0.6885 vs 0.691 (2 folds); round
5 400,000 + 100,000 rows 0.6883 (2 folds) kept; width factor 1, no blend.
**GIFT-Eval v3 frozen** (`anofox-ml/gift-eval/frozen_choices_v3.json`): two parts with their
own candidate and rows; validation CRPS / naive over all 97 configurations 0.661, MASE / naive
0.987 (90 windows; v2's frozen model 0.696 / 0.999 on its 30 windows).

### GIFT-Eval v3 test run (single shot, v3-test, two parts)

The frozen v3 on the 371,330 test windows, once, as two runs with their own training rows (61
configurations, then the 36 sub-hourly ones); no failure, no naive fill. 1.1 hours wall, 9.9
CPU-hours. Position 144 of 181 by mean CRPS rank (credentia 146th in the same table, v1 152nd,
v2 160th), MASE 1.028, CRPS 0.598 relative to the seasonal naive. Development total: 124.7
CPU-hours, 12.4 hours wall. `anofox-ml/gift-eval/test_scores_v3.csv`, `leaderboard_v3.csv`.
