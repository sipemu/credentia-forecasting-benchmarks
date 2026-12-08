# anofox_ml: status (resume from here)

Branch `anofox-ml`. Pipeline: `sql/features.sql`, `sql/train.sql`, `scripts/mlcore.py`; drivers
`scripts/fev_run.py`, `scripts/gift_run.py` (wrapped by `scripts/fev.sh`, `scripts/gift.sh`, which
log to `ledger/runs.csv`); search aggregate `scripts/search.py`.

## Stages

| Stage | State |
|---|---|
| Pipeline + smoke tests (fev 5 tasks, GIFT 2 configurations) | done |
| fev-bench search round 1 (all groups + each dropped, 100 tasks), run `s1` | running |
| fev-bench search path (drop groups in round-1 order while the aggregate improves) | - |
| fev-bench freeze (`fev-bench/frozen_choices.json`, commit) | - |
| fev-bench test run (`runs/test`), leaderboard | - |
| GIFT-Eval search, freeze, test, leaderboard | - |
| FETS | - |
| README, top-level README | - |

## Resume

A run resumes where it stopped: rerun the same command (same `--name`); finished
(task, candidate) pairs in `runs/<name>/results.csv` are skipped. Logs: `fev-bench/<name>.log`.

    anofox-ml/scripts/fev.sh aml-1 "<what>" --split validation --name s1 --workers 4 --threads 4 --candidates '<json>'
    .venv-fev/bin/python anofox-ml/scripts/search.py fev anofox-ml/fev-bench/runs/s1/results.csv
