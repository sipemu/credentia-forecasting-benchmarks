# anofox_ml: status (resume from here)

Branch `anofox-ml`. Pipeline: `sql/features.sql`, `sql/train.sql`, `scripts/mlcore.py`; drivers
`scripts/fev_run.py`, `scripts/gift_run.py` (wrapped by `scripts/fev.sh`, `scripts/gift.sh`, which
log to `ledger/runs.csv`); search aggregate `scripts/search.py`.

## Stages

| Stage | State |
|---|---|
| Pipeline + smoke tests (fev 5 tasks, GIFT 2 configurations) | done |
| fev-bench search round 1, run `s1` | done, discarded (band unit bug, ledger aml-1) |
| fev-bench band unit / loss weight tests (`band_d`, `band_s`, `w1`) | done (aml-2): d with fallback, weight s |
| fev-bench backward elimination, run `s2`: round 1 (aml-3) dropped tsf (0.845 -> 0.840) | done |
| fev-bench round 2 (aml-4, 7 candidates without tsf) | running |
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
