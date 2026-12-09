# anofox_ml: status

All stages done (branch `anofox-ml`, not pushed). Results and method: `README.md`; every
iteration: `../ledger/iterations.md` ("anofox_ml"); costs: rows `aml-*` of `../ledger/runs.csv`.

| Stage | State |
|---|---|
| Pipeline, smoke tests, development fixes (aml-0 .. aml-2) | done |
| fev-bench search (`runs/s2`, 3 rounds), frozen (ec8ba51), test run | done: 52 of 60, SQL skill 14.4% |
| GIFT-Eval search (`runs/s1`, 2 rounds), frozen (ea3394a), test run | done: 151 of 179, CRPS 0.622 |
| FETS development search (`runs/s1`), frozen (80e374d), evaluation run | done: 11 of 11, 16 of 18 |
| READMEs (this directory, top level) | done |

Not committed (gitignored): `*/runs/` (full run outputs), logs, `.duckdb_ext/`,
`../fets/results/scores_anofox_ml.parquet` (regenerate: `FETS_MODEL=anofox_ml score.py`; the
evaluation forecast CSV, 287 MB, was deleted after scoring: rerun `fets_run.py --split eval`).
