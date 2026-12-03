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
