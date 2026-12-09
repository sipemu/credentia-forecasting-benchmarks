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
| fev-bench rounds 2-3 (aml-4, aml-5): dropped roll, then stop | done |
| fev-bench frozen (ec8ba51), test run done (9472443) | done |
| GIFT-Eval search run `s1`: round 1 dropped int (0.6990 -> 0.6983); round 2 (aml-g2) | running |
| GIFT-Eval freeze, test, leaderboard | - |
| FETS | - |
| README, top-level README | - |

## Resume

A run resumes where it stopped: rerun the same command (same `--name`); finished
(task, candidate) pairs in `runs/<name>/results.csv` are skipped. Logs: `fev-bench/<name>.log`.

    anofox-ml/scripts/fev.sh aml-1 "<what>" --split validation --name s1 --workers 4 --threads 4 --candidates '<json>'
    .venv-fev/bin/python anofox-ml/scripts/search.py fev anofox-ml/fev-bench/runs/s1/results.csv
