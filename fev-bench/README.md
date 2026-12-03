# fev-bench: realistic forecasting tasks

credentia (Bayesian inference in Rust by data-zoo; proprietary, not in this repo), run
through its command-line tool only, on fev-bench: Shchur et al., *fev-bench: A Realistic
Benchmark for Time Series Forecasting*, arXiv 2509.26468. 100 tasks
(`benchmarks/fev_bench/tasks.yaml` of [autogluon/fev](https://github.com/autogluon/fev),
commit 926e5a1; data [autogluon/fev_datasets](https://huggingface.co/datasets/autogluon/fev_datasets)),
35 with multivariate targets, 30 with known covariates (weather, load forecasts, prices,
promotions, holidays). The other models' scores are the published ones
(`benchmarks/fev_bench/results/*.csv`, 58 models); no other model was run here.

## Result

On the scaled quantile loss (SQL), fev-bench's main metric: position **47 of 59** by win
rate, **skill score 30.4%** (the SQL is on average 30% below the seasonal naive's).
Computed with the fev repo's own leaderboard code (`scripts/generate_fev_bench_figures.py`):

| Position | Model | Win rate (%) | Skill score (%) |
|---|---|---|---|
| 1 | ChakraTS | 89.0 | 51.4 |
| 24 | Chronos-2 | 58.1 | 47.3 |
| 35 | TiRex | 46.2 | 42.6 |
| 36 | TimesFM-2.5 | 43.2 | 42.2 |
| 45 | Chronos-Bolt | 31.9 | 38.9 |
| 46 | TFT | 24.3 | 32.2 |
| **47** | **credentia** | **21.9** | **30.4** |
| 48 | Stat. Ensemble | 21.2 | 20.7 |
| 50 | PatchTST | 20.2 | 30.1 |
| 52 | AutoARIMA | 17.5 | 21.3 |
| 53 | AutoETS | 15.8 | -26.8 |
| 57 | Seasonal Naive | 7.4 | 0.0 |

Point forecasts (MASE): position 51 of 59, skill score 17.3%. On the 30 tasks with known
covariates (the FETS setting): position 42 of 59, skill score 35.0% (Chronos-2 48.8,
TabPFN-TS 44.6, TiRex 37.9, Stat. Ensemble 15.1); BART with the covariates was chosen in 15
of them. Tables: `results/leaderboard_SQL.csv`, `leaderboard_MASE.csv`,
`leaderboard_SQL_covariate_tasks.csv`; per task: `runs/test/summaries.csv`.

SQL relative to the seasonal naive, per task:

```
SQL / naive | credentia                 | Chronos-2
       <0.3 | ###                   3   | #########             9
    0.3-0.4 | ####                  4   | ##########           10
    0.4-0.5 | ########              8   | ##############       14
    0.5-0.6 | #########             9   | #####################21
    0.6-0.7 | ################     16   | ##################   18
    0.7-0.8 | #####################21   | ################     16
    0.8-0.9 | ######################22  | #########             9
    0.9-1.0 | ###########          11   | ###                   3
    1.0-1.1 | ###                   3   |                       0
   1.1-1.25 | ##                    2   |                       0
   1.25-1.5 | #                     1   |                       0
```

Median ratio 0.74 (Chronos-2 0.58). Worse than the naive on 6 tasks: LOOP_SEATTLE_5T
(1.27), epf_pjm (1.15), uk_covid_nation_1W/new (1.12), redset_5T (1.09), kdd_cup_2022_10T
(1.04), ..: 5- and 10-minute series and volatile ones.

## The model

The same as for GIFT-Eval (`../gift-eval/README.md`, `../common/bartss.py`,
`scripts/run_bss.py`), with the task's numeric known covariates as BART features next to
the calendar (as FETS used the weather), the period from the task's `seasonality`, and
multivariate targets forecast as separate univariate series (fev's `as_univariate=True`).
Per task, chosen on validation windows: BART on/off (on in 34), transform (log in 33),
kappa (0.2 to 2.0), by SQL, or by WQL where SQL is undefined on the validation contexts
(9 tasks).

## Protocol

- Windows and metrics: `fev.Benchmark.from_yaml(tasks.yaml)`, `task.iter_windows()`,
  `task.evaluation_summary()`. Checked (`scripts/check.py`, all 100 tasks): the seasonal
  naive on the test windows reproduces the published MASE (to 1e-10, except tasks with
  missing values where the published naive fills them differently).
- **No development on test windows.** Validation: each task's own definition with
  min(3, test windows) windows moved back so that the last horizon ends at or before the
  first test cutoff (`run.py validation_task`; `check.py` verifies it for every task);
  fewer where the history is too short (rossmann_1W: 1). The frozen choices:
  `runs/validation_choices.json` (commit 1db6b8b); the test windows were forecast once.
- Leaderboard (`scripts/leaderboard.py`): the published summaries plus credentia's,
  through the fev repo's `compute_leaderboard` (baseline Seasonal Naive, leaky tasks
  imputed with Chronos-Bolt, failures with the baseline; credentia had none).

## Cost

Development (3 iterations on validation windows, plus restarts after an out-of-memory
kill and data issues): 76.0 CPU-hours. Test run: 42.9 CPU-hours, 4.9 hours wall on 16
processes. LLM tokens: shared with GIFT-Eval, see `../README.md`.

## Reproducing

```
uv venv -p 3.11 ../.venv-fev && VIRTUAL_ENV=../.venv-fev uv pip install fev polars
git clone https://github.com/autogluon/fev data/upstream   # tasks, published results, leaderboard code
../.venv-fev/bin/python scripts/run_bss.py --split validation --name val
../.venv-fev/bin/python scripts/run_bss.py --split test --name test --choices runs/validation_choices.json
../.venv-fev/bin/python scripts/leaderboard.py runs/test/summaries.csv --metric SQL
```

The datasets download on first use into `data/hf`.
