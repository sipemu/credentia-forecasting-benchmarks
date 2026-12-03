"""Checks of the fev-bench pipeline (no credentia involved):
1. the seasonal naive on the test windows reproduces the published MASE
   (results/seasonal_naive.csv), so windows and scoring are the official ones;
2. every validation window's horizon ends at or before the first test cutoff.

Usage: check.py [task ...]
"""
import sys

import numpy as np
import pandas as pd

import run as R

pub = pd.read_csv(R.HERE / "data" / "upstream" / "benchmarks" / "fev_bench" / "results" / "seasonal_naive.csv")
bench = R.fev.Benchmark.from_yaml(str(R.TASKS))
names = sys.argv[1:] or [t.task_name for t in bench.tasks]
for task in [t for t in bench.tasks if t.task_name in names]:
    task.load_full_dataset()
    preds = []
    for window in task.iter_windows():
        ctx = R.contexts_of(window, None)
        nq = R.seasonal_naive(ctx, task.horizon, task.seasonality)
        preds.append(R.to_predictions(nq, nq[:, 4, :], window, task.quantile_levels))
    mase = task.evaluation_summary(preds, model_name="snaive")["MASE"]
    ref = pub.loc[pub.task_name == task.task_name, "MASE"].iloc[0]
    val = R.validation_task(task)
    val.load_full_dataset()
    test_first = task.cutoffs[0]
    ok = True
    for c in val.cutoffs:
        if isinstance(c, int):
            ok &= c + task.horizon <= test_first
        else:
            end = pd.Timestamp(c) + task.horizon * pd.tseries.frequencies.to_offset(task.freq)
            ok &= end <= pd.Timestamp(test_first)
    print(f"{task.task_name:40s} MASE {mase:.6f} published {ref:.6f} rel.diff {abs(mase / ref - 1):.1e}  "
          f"validation before test: {ok}", flush=True)
