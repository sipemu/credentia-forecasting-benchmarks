# credentia on public forecasting benchmarks

[credentia](https://github.com/sipemu/credentia) (Bayesian inference in Rust by data-zoo;
proprietary, not in this repo) on three public forecasting benchmarks, run through its
command-line tool only. The other models' scores are the benchmarks' published ones; no
other model is run here.

| Benchmark | What | credentia | Position | For comparison |
|---|---|---|---|---|
| [FETS](fets/README.md)* | 28 public energy series, 8,820 windows, ECMWF weather | NRMSE 0.425, nCRPS 0.483 (medians) | **2 of 10** (all series), **2 of 17** (series with weather) | Chronos-2 1st |
| [GIFT-Eval](gift-eval/README.md) | 97 configurations, 23 datasets, 371,330 windows | MASE 0.835, CRPS 0.593 (relative to the seasonal naive) | **145 of 178** | Chronos-2 88th (0.698 / 0.485), AutoARIMA 167th |
| [fev-bench](fev-bench/README.md) | 100 tasks, 30 with known covariates | SQL skill score 30.4% | **47 of 59** (win rate); 42 of 59 on the covariate tasks | Chronos-2 24th (47.3%), Stat. Ensemble 48th |

\* FETS was not built and evaluated the same way as the other two: its test windows were
used seven times during development, and its costs were not recorded (see
[FETS was built differently](#fets-was-built-differently)). Its result is not
comparable with the single-shot results of GIFT-Eval and fev-bench.

## A second model: anofox_ml (global LightGBM)

Run later under the same protocol, with every choice frozen on validation windows before a
single test run (on FETS too): one global direct multi-horizon LightGBM per task,
configuration or horizon, in the style of a production demand-forecasting pipeline, built in
DuckDB with the anofox_ml extension (`anofox-ml/README.md`).

| Benchmark | anofox_ml v1 | v2 (second entry) | credentia's position |
|---|---|---|---|
| FETS | NRMSE 0.554, nCRPS 0.672; 11 of 11 (all series), 16 of 18 (with weather) | 0.524, 0.644; 10 of 12, 12 of 19 | 2, 2 |
| GIFT-Eval | MASE 1.039, CRPS 0.622; 151 of 179 | 1.023, 0.638; 159 of 180; **v3: 1.028, 0.598; 144 of 181** | 145 (146 with v3) |
| fev-bench | SQL skill 14.4%; 52 of 60 | 26.7%; 53 of 61 (MASE skill 17.8%) | 47 |

v2 was developed after v1's test results were known; all v2 choices were made on validation
windows only, and each test set was forecast once more (`anofox-ml/README.md`, "v2"). v3 (GIFT-Eval
only) was developed after v1's and v2's test results were known, with 90 validation windows per
configuration and fold checks; all its choices on validation windows; one test run ("v3").
It ranks below credentia on all three, near the classical statistical baselines; its point
forecasts are weaker than the seasonal naive's on GIFT-Eval (MASE above 1), while its
conformal bands keep its CRPS close to credentia's. v1 is cheap to test: 6.2 CPU-hours for the
three test runs (credentia: 150 on GIFT-Eval and fev-bench), 76 CPU-hours of development,
mostly the feature-group search.

## One model

The model was first built for FETS (`fets/`); GIFT-Eval and fev-bench use the same
structure, adapted (`common/bartss.py`):

1. **BART** on calendar features (time of day, weekday, day of year) and, where the task
   has them, known covariates (weather on FETS; weather, load forecasts, prices,
   promotions on fev-bench), fitted per series on history before the forecast windows:
   `credentia fit "yt ~ 1 + bart(..)"` / `credentia predict`.
2. A **structural state space** on BART's residuals: local level, AR(1), trigonometric
   seasonality (`common/models/ar_fourier.cred`), its variances learned by credentia:
   `credentia run` (FETS) or `credentia forecast report --cred` (GIFT-Eval, fev-bench).
3. **Forecast** = BART + residual forecast with the variances added; per series, task or
   configuration, chosen on validation windows only: BART or not, identity or log scale,
   an interval width factor (and on FETS the AR coefficient and a time-of-day spread).

It runs on a CPU without pretraining. Where calendar and covariates explain the series
(energy load with weather, FETS), it is close to the best foundation model; on the broad
benchmarks it ranks with the trained deep models (PatchTST, TFT) and ahead of the
classical statistical baselines (AutoARIMA, AutoETS, AutoTheta, their ensemble; on
GIFT-Eval one statistical submission, FLAIR, is four places ahead), behind the
pretrained foundation models.

## Experiment setting

**Hardware and software.** One laptop: Intel Core i9-13900H (14 cores, 20 threads),
62 GB RAM, Linux 6.18 (Manjaro); no GPU. credentia 0.16.2 (9740cd24) as a prebuilt binary,
used only through its command line (`credentia fit`, `predict`, `run`, `forecast report`);
Python 3.11 only for data handling and scoring: gift-eval with gluonts 0.15.1, fev 0.10.0.
The forecast calls run 8 to 16 at a time, one thread each (`common/credentia_cli.py`).

**Protocol** (GIFT-Eval and fev-bench; FETS in `fets/README.md`):

1. **The benchmarks' own windows, metrics and aggregation.** gift-eval's `Dataset` with
   gluonts' `evaluate_forecasts` (MASE, CRPS), fev's `Task.evaluation_summary` (SQL,
   MASE) and the fev repo's leaderboard code; checked by reproducing the published
   seasonal naive (`gift-eval/scripts/gift.py`, `fev-bench/scripts/check.py`).
2. **Validation windows only for development.** GIFT-Eval: the last min(5, test windows)
   windows before each series' first test window, a fixed sample of 30 per
   configuration (seed 0). fev-bench: each task's own definition with min(3, test
   windows) windows moved back so the last horizon ends at or before the first test
   cutoff (checked for all 100 tasks). The model structure, periods, harmonics and the
   per-configuration and per-task choices (BART on/off, transform, interval width) were
   all decided there.
3. **Freeze, then one test run.** The choices were committed (1db6b8b,
   `*/runs/validation_choices.json`) before any test window was forecast; each test set
   was then forecast once. The GIFT-Eval test run was interrupted once by a data-path
   problem (a window with no data before credentia's hold-out): fixed without touching
   the model or using test scores, the finished configurations kept
   (`ledger/iterations.md`).
4. **Other models: published scores only.** GIFT-Eval: 177 models of
   `SalesforceAIResearch/gift-eval/results` (commit 40124b1); fev-bench: 58 models of
   `autogluon/fev/benchmarks/fev_bench/results` (commit 926e5a1). No other model was run.

### FETS was built differently

FETS came first, before this protocol and before the ledger:

- **Developed with a Rust harness on the credentia library**, not the command line: 11
  development rounds on a split whose horizons end before the evaluation block, then
  ported to the CLI and rerun (`fets/README.md`; the CLI reproduces the harness).
- **The evaluation windows were used seven times.** Each of seven versions (v1 to v7) was
  frozen on the development split and then run on the evaluation windows; v7 is the one
  reported. The later versions were designed knowing the earlier versions' evaluation
  results, so the choice of v7 is informed by the test windows and its result is
  optimistic compared with a single shot.
- **No cost accounting:** neither the CPU time of the development and evaluation runs nor
  the LLM tokens were recorded.
- What carried over to GIFT-Eval and fev-bench: the model's structure (BART + level,
  AR(1), Fourier state space) and the per-series choices (transform, width factor). These
  came from FETS' development, including its seven evaluations; on GIFT-Eval and
  fev-bench they were re-decided on validation windows only.

## Costs

Everything spent from the request to the final tables, measured as it happened
(`ledger/runs.csv`: wall and CPU time of every run, from the operating system's
accounting of the run and all its credentia processes; `ledger/tokens.py`: every model
call in the Claude Code transcripts, subagents included, each message once):

| | GIFT-Eval | fev-bench | Total |
|---|---|---|---|
| Development iterations (validation windows only) | 8 | 3 | 11 |
| Development runs (of which ended by an error or stopped) | 17 (8) | 8 (5) | 25 |
| CPU time, development | 14.8 h | 76.0 h | 90.8 h |
| CPU time, test run | 107.1 h | 42.9 h | 150.0 h |
| Wall time, development | 1.7 h | 7.2 h | 8.9 h |
| Wall time, test run | 14.7 h | 4.9 h | 19.6 h |

Of the development CPU time, 69.6 h went into runs that ended with an error (5.0 h
GIFT-Eval, 64.6 h fev-bench, mostly an out-of-memory kill on M5's 30k series); their
finished configurations and tasks were kept, so it is not all lost work. The GIFT-Eval
test run's 107.1 h include 31.6 h of the first attempt, whose 12 configurations were kept.

**LLM tokens and their price** (Claude Opus 5.5 in Claude Code; both benchmarks were
developed in one interleaved session, so they are not split; up to and including this
cost table). Priced with the official API table
([platform.claude.com/docs/en/about-claude/pricing](https://platform.claude.com/docs/en/about-claude/pricing),
read 2026-12-04; every call at standard speed and global routing, all cache writes
1-hour writes, the 1M context at standard rates) and converted at the ECB euro reference
rate of 2026-12-03 (1 EUR = 1.0827 USD):

| | Tokens | USD per million | Cost (USD) | Cost (EUR) |
|---|---|---|---|---|
| Input, uncached | 708 | 4.00 | 0.00 | 0.00 |
| Cache writes (1 hour) | 4,094,460 | 8.00 | 32.76 | 30.26 |
| Cache reads | 103,024,776 | 0.20 | 20.60 | 19.03 |
| Output (48k of them thinking) | 211,995 | 20.00 | 4.24 | 3.92 |
| **Total (306 model calls)** | 107.3M | | **57.60** | **53.20** |

At API prices: about EUR 53 for finding the models and running two benchmarks, next to
240 CPU-hours (development and test runs). The cost is the conversation re-read from the
prompt cache on every call (cache writes and reads: 92% of it), not the output.
`ledger/tokens.py` recomputes it (`--usd-per-eur` for another rate).

FETS is not included: its development and evaluation runs predate this ledger
and were not measured.

## Where credentia has an advantage, and where not

Per configuration and task: credentia's rank among all published models (GIFT-Eval by
CRPS, 178 models; fev-bench by SQL, 59 models) and its error relative to Chronos-2's
(< 1: better). Tables: `gift-eval/results/ranks_by_config.csv`,
`fev-bench/results/ranks_by_task.csv` (`scripts/analysis.py`).

**At or near the top: known future drivers.** On fev-bench, the tasks with known
covariates that matter (promotions, holidays, opening days, prices, weather, load
forecasts): rohlik_orders_1W 6th of 59 (0.95 x Chronos-2), rossmann_1D 15th (0.91),
m5_1W 24th (0.99), entsoe_1H 30th (0.98), epf_de and proenfo 36th-37th. Chronos-2 is
beaten on 4 of the 100 tasks, all with covariates. The same as FETS (2nd of 17 with
weather): where the drivers of the future are known, BART on them plus the state space
competes with the foundation models. On GIFT-Eval (no covariates) the best are calm
daily and weekly series: ett1/W 3rd of 178, kdd_cup_2018/D 13th; Sales the best domain.

**At the bottom:**

| Where | Example | vs Chronos-2 | Likely reason |
|---|---|---|---|
| Trending, non-stationary series | uk_covid cumulative (rank 57/59), world_life_expectancy, us_consumption, fred_md; GIFT covid_deaths | 1.2-3.2x | no trend component: a random-walk level and a mean-reverting AR(1) cannot extrapolate growth (mostly still better than the naive) |
| Very high frequency, period > 100 | 5- and 10-minute data: fev tasks with period > 100, GIFT 5T/10T (the lowest median ranks) | 1.3-1.7x on average | 6 harmonics are too few for daily profiles of 144-1440 steps; no weekly cycle (too slow in iteration 4) |
| Hourly series without real drivers | jena_weather/H, electricity/H/short (173rd of 178) | 1.5-1.9x | BART has only the calendar |
| Multivariate targets | 35 fev tasks | 1.47x (univariate: 1.25x) | each target forecast alone; the foundation models use the other series |

Calendar-only BART did not pay off: on GIFT-Eval the configurations where validation
chose BART did worse against Chronos-2 (1.30x) than those without (1.19x). A reading,
not tested: choosing BART on 30 validation windows overfits when it only has the
calendar.

**Patterns for future projects:**

1. **Known future covariates that explain the target: use BART + state space.**
   Retail demand (promotions, prices, holidays), energy load and prices (weather, load
   forecasts). It comes closest to the foundation models there and beats Chronos-2 on
   some tasks (on all 30 covariate tasks: skill score 35.0% vs Chronos-2's 48.8%;
   FETS: 2nd behind Chronos-2), on a CPU, without pretraining, with interpretable parts
   (BART's effects, the state's components).
2. **No covariates: start from a foundation model** (Chronos-2, TiRex). The Bayesian
   model then earns its place by interpretability, calibrated uncertainty, or as one
   expert in `credentia forecast`'s calibrated combination.
3. **Before using it, close the gaps found here**, each as a candidate chosen on
   validation: a damped trend (`statespace.cred` has `damped_trend`) for macro,
   epidemic and cumulative series; more harmonics or a cheap weekly term for 5-15
   minute data; a BART pooled across series for panels and multivariate targets; a
   stricter rule for switching BART on (a margin over no-BART on enough windows).
4. **A quick test of fit for a new data set:** how much of the variance do known
   future covariates explain? Much: this model. Mostly trend, or high-frequency data
   without drivers: a trend component or a foundation model.

## What the missing features mean

How much of the gap to Chronos-2 the weak spots explain: credentia's error relative to
Chronos-2's (geometric mean over tasks or configurations) and each group's share of the
total log-gap (groups overlap).

| fev-bench group | Tasks | Error vs Chronos-2 | Share of the gap |
|---|---|---|---|
| Multivariate targets (no cross-series learning) | 35 | 1.47x | 49% |
| High frequency, period > 100 (too little seasonal detail) | 15 | 1.68x | 28% |
| Trending, macro, epidemic (no trend component) | 17 | 1.37x | 19% |
| Any of these three | 46 | 1.45x | 62% |
| None of them | 54 | 1.22x | 38% |
| All tasks | 100 | 1.32x | 100% |

On GIFT-Eval the gap is spread evenly: 5- and 10-minute data 1.30x, hourly 1.23x, daily
or slower 1.20x (all configurations 1.22x); no single missing feature drives it.

1. **A baseline gap remains.** Without the three weaknesses the error is still about
   1.2x Chronos-2's: the price of a local model fitted per series on at most 2,000
   points without pretraining, against models that learned from millions of series.
   More components do not close it.
2. **The missing features are worth a few places, not the top tier.** If the weak
   fev-bench tasks were at the level of the others (1.22x), the skill score would rise
   from about 30% to roughly 36%, around position 44 of 59 instead of 47: past TFT and
   Chronos-Bolt, behind Chronos-2 (47%), TiRex and TimesFM. An upper bound for perfect
   fixes, not a measurement.
3. **Order of value for credentia:** learning across series (a pooled BART or panel
   features; the largest share), a cheap long-period seasonality (more harmonics,
   multiple seasonalities), a damped trend (`statespace.cred` has `damped_trend`; the
   cheapest).
4. **These benchmarks undersell the model's strength.** GIFT-Eval has no covariates,
   fev-bench has them on 30% of its tasks: they measure mostly univariate forecasting,
   the foundation models' home ground. Where future drivers are known credentia comes
   closest (1.27x; ahead of Chronos-2 on 4 tasks; 2nd on FETS).
5. **The causes are inferred, not tested:** read from where the losses cluster. Testing
   a fix means new validation runs and a new single-shot test run reported as a second
   entry; rerunning on the used test windows would repeat FETS' problem.

Tool gaps met on the way (they cost time and robustness, not much rank):
`credentia forecast report` ignores `--threads` and keeps every series' outputs in
memory (an out-of-memory kill on M5's 30k series); the forecast quantiles come from a
normal approximation of the residual model's quantiles.

## Layout

```
fets/        FETS: data preparation, the CLI driver, scores, ranking tables
gift-eval/   GIFT-Eval: windows and scoring (gift.py), drivers, leaderboard
fev-bench/   fev-bench: validation tasks, drivers, checks, leaderboard
common/      the CLI calls (credentia_cli.py), the BART + state-space model (bartss.py),
             the .cred models
ledger/      tokens (tokens.py), CPU and wall time per run (runs.csv, run.py, dev.sh),
             every development iteration (iterations.md)
bin/         the credentia binary (not committed)
```

No data, forecasts or other models' predictions are committed (size, and the licences of
some series); each benchmark's README says how to fetch them.
