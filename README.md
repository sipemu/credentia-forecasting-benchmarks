# credentia on public forecasting benchmarks

[credentia](https://github.com/sipemu/credentia) (Bayesian inference in Rust by data-zoo;
proprietary, not in this repo) on three public forecasting benchmarks, run through its
command-line tool only. The other models' scores are the benchmarks' published ones; no
other model is run here.

| Benchmark | What | credentia | Position | For comparison |
|---|---|---|---|---|
| [FETS](fets/README.md) | 28 public energy series, 8,820 windows, ECMWF weather | NRMSE 0.425, nCRPS 0.483 (medians) | **2 of 10** (all series), **2 of 17** (series with weather) | Chronos-2 1st |
| [GIFT-Eval](gift-eval/README.md) | 97 configurations, 23 datasets, 371,330 windows | MASE 0.835, CRPS 0.593 (relative to the seasonal naive) | **145 of 178** | Chronos-2 88th (0.698 / 0.485), AutoARIMA 167th |
| [fev-bench](fev-bench/README.md) | 100 tasks, 30 with known covariates | SQL skill score 30.4% | **47 of 59** (win rate); 42 of 59 on the covariate tasks | Chronos-2 24th (47.3%), Stat. Ensemble 48th |

## One model

The same model on all three (`common/bartss.py`; `fets/` has the original version):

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

## Fair evaluation

- Windows, metrics and aggregation are the benchmarks' own code (FETS' metrics, gift-eval's
  `Dataset` and gluonts, fev's `Task` and leaderboard code); each was checked by
  reproducing the published seasonal naive.
- No development on test windows: every design choice was made on validation windows
  that end before the first test window, then frozen (GIFT-Eval and fev-bench: commit
  1db6b8b, `*/runs/validation_choices.json`); the test windows were forecast once.
- The test runs had interruptions (data and memory issues, not model changes); they are
  documented with their fixes in `ledger/iterations.md`.

## Cost of finding the models (GIFT-Eval and fev-bench)

Everything spent from the request to the final tables (`ledger/`):

| | GIFT-Eval | fev-bench |
|---|---|---|
| Development iterations (validation only) | 8 | 3 |
| CPU time, development | 14.8 h | 76.0 h |
| CPU time, test run | 107.1 h | 42.9 h |
| Wall time, test run | 14.7 h | 4.9 h |

LLM (Claude Opus 5.5 in Claude Code, both benchmarks together, `ledger/tokens.py`, up to
this README): 277 model calls, 184k output tokens (43k of them thinking), 92.6M input
tokens, of which 88.6M were cache reads and 4.0M cache writes. Every development and test run is a
row of `ledger/runs.csv` (wall and CPU time); every iteration, what it changed and what
the validation said, is in `ledger/iterations.md`. The FETS model's development predates
this ledger (`fets/README.md`).

## Layout

```
fets/        FETS: data preparation, the CLI driver, scores, ranking tables
gift-eval/   GIFT-Eval: windows and scoring (gift.py), drivers, leaderboard
fev-bench/   fev-bench: validation tasks, drivers, checks, leaderboard
common/      the CLI calls (credentia_cli.py), the BART + state-space model (bartss.py),
             the .cred models
ledger/      tokens, CPU time, iterations
bin/         the credentia binary (not committed)
```

No data, forecasts or other models' predictions are committed (size, and the licences of
some series); each benchmark's README says how to fetch them.
