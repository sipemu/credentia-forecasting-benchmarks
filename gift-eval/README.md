# GIFT-Eval: general time series forecasting

credentia (Bayesian inference in Rust by data-zoo; proprietary, not in this repo), run
through its command-line tool only, on GIFT-Eval: Aksu et al., *GIFT-Eval: A Benchmark for
General Time Series Forecasting Model Evaluation*, arXiv 2410.10393. Data:
[Salesforce/GiftEval](https://huggingface.co/datasets/Salesforce/GiftEval) (97 configurations:
23 datasets, 10-second to yearly data, short / medium / long horizons, 371,330 test
windows). The other models' scores are the published ones
([gift-eval `results/`](https://github.com/SalesforceAIResearch/gift-eval/tree/main/results),
commit 40124b1, 177 models); no other model was run here.

## Result

Position **145 of 178** on the leaderboard's ranking (mean rank by CRPS over the 97
configurations); geometric mean over configurations relative to the seasonal naive:
**MASE 0.835, CRPS 0.593**.

| Position | Model | Type | MASE | CRPS |
|---|---|---|---|---|
| 1 | Albert | agentic | 0.631 | 0.432 |
| 88 | Chronos-2 | pretrained | 0.698 | 0.485 |
| 94 | TiRex | zero-shot | 0.716 | 0.488 |
| 98 | TimesFM-2.5 | zero-shot | 0.705 | 0.490 |
| 126 | TabPFN-TS | zero-shot | 0.771 | 0.544 |
| 131 | Moirai base | zero-shot | 0.901 | 0.610 |
| 144 | PatchTST | deep learning, trained | 0.849 | 0.587 |
| **145** | **credentia** | **Bayesian state space + BART, CPU** | **0.835** | **0.593** |
| 146 | TFT | deep learning, trained | 0.915 | 0.605 |
| 162 | DeepAR | deep learning, trained | 1.343 | 0.853 |
| 166 | AutoTheta | statistical | 1.090 | 1.244 |
| 167 | AutoARIMA | statistical | 1.074 | 0.912 |
| 171 | AutoETS | statistical | 1.212 | 7.489 |
| 173 | Seasonal Naive | statistical | 1.000 | 1.000 |

The full table: `results/leaderboard.csv`; per configuration: `runs/test/scores.csv`.

By horizon and domain (geometric means relative to the seasonal naive; Chronos-2 for
comparison):

| | configurations | MASE | CRPS | CRPS Chronos-2 |
|---|---|---|---|---|
| short | 55 | 0.812 | 0.615 | 0.496 |
| medium | 21 | 0.842 | 0.564 | 0.471 |
| long | 21 | 0.892 | 0.567 | 0.472 |
| Nature | 15 | 0.817 | 0.417 | 0.340 |
| Sales | 4 | 0.708 | 0.432 | 0.412 |
| Transport | 15 | 0.697 | 0.540 | 0.451 |
| Web/CloudOps | 20 | 0.805 | 0.578 | 0.469 |
| Healthcare | 5 | 0.688 | 0.618 | 0.423 |
| Energy | 32 | 0.972 | 0.720 | 0.585 |
| Econ/Fin | 6 | 0.909 | 0.839 | 0.735 |

CRPS relative to the seasonal naive, per configuration:

```
CRPS / naive | credentia               | Chronos-2
        <0.3 | #######               7 | ################     16
     0.3-0.4 | #############        13 | ##########           10
     0.4-0.5 | #######               7 | ###############      15
     0.5-0.6 | ###########          11 | ###################  19
     0.6-0.7 | #################### 20 | ##################### 21
     0.7-0.8 | ################     16 | #########             9
     0.8-0.9 | ###############      15 | ####                  4
     0.9-1.0 | ##                    2 | ###                   3
    1.0-1.25 | ###                   3 |                       0
       >1.25 | ###                   3 |                       0
```

Worse than the seasonal naive in 6 configurations (ett2/W/short, solar/W/short,
bizitobs_application/10S/long, electricity/H/short, us_births/M/short, ..).

## The model

The FETS model (`../fets`), adapted to 371k windows; `../common/bartss.py`,
`scripts/run_bss.py`:

1. **BART** (`credentia fit "yt ~ 1 + bart(..)"`, 100 trees, Gibbs sampling) on calendar
   features (time of day for sub-daily data, weekday up to daily, day of year up to
   monthly) per series, fitted once on at most 8,000 rows before the series' first window
   of the split; `credentia predict` (50 draws) gives its mean and spread on every row.
2. **State space** on BART's residuals (`../common/models/ar_fourier.cred`): local level,
   AR(1) with phi 0.95, trigonometric seasonality with min(6, (period - 1) / 2)
   harmonics; the variances integrated out by `credentia forecast report --cred`, one
   backtest origin, context at most 2,000 points. Period: 288 (5 min), 144 (10 min),
   96 (15 min), 24 (hourly), 7 (daily), 52 (weekly), 12, 4, 1; else gluonts' seasonality.
3. **Forecast** = BART + residual forecast; the residual quantiles widened by BART's
   variance and a width factor kappa, in the identity or the log scale.

Per configuration, chosen on validation windows (below): BART on/off (on in 29), transform
(log in 40), kappa (0.2 to 2.0).

## Protocol

- **Windows and metrics as the official notebooks** (`notebooks/naive.ipynb`):
  `gift_eval.data.Dataset(..).test_data`, multivariate series split into univariate ones,
  9 quantiles, gluonts' `evaluate_forecasts` (MASE, mean weighted quantile loss = CRPS).
  Checked: the seasonal naive's MASE from `scripts/gift.py` equals the published one
  (`m4_weekly`, `ett1/H/long`, `us_births/D`: to 9 digits).
- **No development on test windows.** Validation: the same construction on each series
  cut before its first test window, the last min(5, test windows) windows of h steps,
  a fixed random sample of 30 per configuration. Every choice (model structure, period,
  harmonics, the per-configuration choices) was made there; the frozen choices are in
  `runs/validation_choices.json` (commit 1db6b8b); the test windows were forecast once.
- The test run stopped once (a window whose 17 observed values all lay in the backtest's
  hold-out; credentia refused it). The fallback for windows with too little data was
  corrected to count values before the hold-out; it changes no window that ran before,
  the 12 finished configurations were kept, the run resumed (`../ledger/iterations.md`).
- Leaderboard aggregation (`scripts/leaderboard.py`): per configuration the ratio to the
  Seasonal_Naive's published scores, geometric mean over configurations; the position is
  the mean over configurations of the rank by CRPS among all 178 models.

## Cost

Development (8 iterations on validation windows): 14.8 CPU-hours. Test run: 107.1
CPU-hours, 14.7 hours wall on 8-16 processes (one CPU, 20 threads). LLM tokens: shared
with fev-bench, see `../README.md`.

## Reproducing

```
uv venv -p 3.11 ../.venv-gift && VIRTUAL_ENV=../.venv-gift uv pip install \
    "salesforce-gift-eval @ git+https://github.com/SalesforceAIResearch/gift-eval.git" polars "pyarrow<17"
# data: Salesforce/GiftEval into data/gifteval; gift-eval's results/ and notebooks/ into data/upstream
../.venv-gift/bin/python scripts/run_bss.py --split validation --name val --sample 30
../.venv-gift/bin/python scripts/run_bss.py --split test --name test --choices runs/validation_choices.json
../.venv-gift/bin/python scripts/leaderboard.py runs/test/scores.csv
```

The credentia binary: `../bin/credentia` (0.16.2) or env `CREDENTIA`. `scripts/run.py` is
the plain `credentia forecast` driver of the first iterations.
