"""credentia (command line only) on fev-bench: every task's windows as in fev
(`fev.Benchmark.from_yaml(tasks.yaml)`), multivariate targets as separate
univariate series (fev's `as_univariate=True`), covariates not used; each
series' context is one series of `credentia forecast report`
(common/credentia_cli.py). Scored by `task.evaluation_summary`.

Two splits:
  test        the official windows (forecast once, at the end)
  validation  VAL_WINDOWS windows of the same task, moved back so that the
              last one's horizon ends at the first test cutoff: no test-period
              value is scored or seen.

  run.py --split validation --name dev01 [--models auto] ...
  run.py --split test --name final

Writes runs/<name>/summaries.csv (fev's summary per task, plus the seasonal
naive's SQL and MASE on the same windows as the reference on validation).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import shutil
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(HERE / "data" / "hf"))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fev  # noqa: E402

sys.path.insert(0, str(HERE.parent / "common"))
import credentia_cli  # noqa: E402

TASKS = HERE / "data" / "upstream" / "benchmarks" / "fev_bench" / "tasks.yaml"
VAL_WINDOWS = 3


def validation_task(task: fev.Task, v: int | None = None) -> fev.Task:
    """The task's windows moved back: v (default VAL_WINDOWS) windows with the
    same step, the last horizon ending at the first test cutoff."""
    v = min(v or VAL_WINDOWS, task.num_windows)
    s, h = task.window_step_size, task.horizon
    if isinstance(task.initial_cutoff, int):
        back = (v - 1) * s + h
        return dataclasses.replace(task, num_windows=v, initial_cutoff=task.initial_cutoff - back)
    task.load_full_dataset()
    step = pd.tseries.frequencies.to_offset(s) if isinstance(s, str) else pd.tseries.frequencies.to_offset(task.freq) * s
    freq = pd.tseries.frequencies.to_offset(task.freq)
    test0 = pd.Timestamp(task.initial_cutoff)
    first = test0 - h * freq - (v - 1) * step
    # Anchored offsets (W-SUN with a Friday cutoff) can land late: step back until the
    # last validation horizon ends at or before the first test cutoff.
    while first + (v - 1) * step + h * freq > test0:
        first -= pd.Timedelta(days=1) if freq.n == 1 and freq.name.startswith("W") else freq
    return dataclasses.replace(task, num_windows=v, initial_cutoff=first.isoformat())


def contexts_of(window, max_context: int | None):
    """Contexts in fev's univariate order (items cycling through the targets)."""
    past, _, _ = fev.convert_input_data(window, adapter="nixtla", as_univariate=True)
    out = []
    for _, g in past.groupby("unique_id", sort=False):
        y = g["y"].to_numpy(dtype=float)
        out.append(y[-max_context:] if max_context else y)
    return out


def to_predictions(q: np.ndarray, point: np.ndarray, window, quantile_levels) -> "datasets.DatasetDict":  # noqa: F821
    n, _, h = q.shape
    df = pd.DataFrame({"predictions": point.reshape(-1)})
    for k, p in enumerate(credentia_cli.QUANTILES):
        df[str(p)] = q[:, k, :].reshape(-1)
    df = df.fillna(0.0)
    return fev.utils.convert_forecast_df_to_predictions(df, horizon=h, quantile_levels=quantile_levels,
                                                         target_columns=window.target_columns)


def seasonal_naive(contexts, h, season):
    out = []
    for y in contexts:
        y = y[np.isfinite(y)] if np.isfinite(y).any() else np.zeros(1)
        s = season if len(y) >= season else 1
        f = np.tile(y[-s:], math.ceil(h / s))[:h]
        out.append(np.repeat(f[None], len(credentia_cli.QUANTILES), 0))
    return np.array(out)


def period_for(task: fev.Task, a) -> int:
    p = task.seasonality
    return min(p, a.period_cap) if a.period_cap else p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["validation", "test"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tasks", default="all", help="comma-separated task names, or all")
    ap.add_argument("--models", default="auto")
    ap.add_argument("--method", default="stacking")
    ap.add_argument("--max-origins", type=int, default=1)
    ap.add_argument("--max-context", type=int, default=2000)
    ap.add_argument("--period-cap", type=int, default=None)
    ap.add_argument("--point", choices=["median", "mean"], default="median")
    ap.add_argument("--extra", default="")
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    out = HERE / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps({**vars(a), "credentia": credentia_cli.version()}, indent=1))
    path = out / "summaries.csv"
    done = set(pd.read_csv(path)["task_name"]) if path.exists() else set()
    bench = fev.Benchmark.from_yaml(str(TASKS))
    tasks = [t for t in bench.tasks if a.tasks == "all" or t.task_name in a.tasks.split(",")]
    t0 = time.time()
    for task in tasks:
        if task.task_name in done:
            continue
        task = validation_task(task) if a.split == "validation" else task
        task.load_full_dataset()
        period = period_for(task, a)
        preds, naive, secs = [], [], 0.0
        for w, window in enumerate(task.iter_windows()):
            ctx = contexts_of(window, a.max_context)
            ctx = [np.where(np.isfinite(y), y, np.nan) for y in ctx]
            work = HERE / "work" / a.name / f"{task.task_name}_{w}"
            q, m, s = credentia_cli.forecast_panel(ctx, task.horizon, period, work, models=a.models, method=a.method,
                                                   max_origins=a.max_origins, extra=a.extra.split(), jobs=a.jobs)
            secs += s
            point = q[:, 4, :] if a.point == "median" else m
            preds.append(to_predictions(q, point, window, task.quantile_levels))
            nq = seasonal_naive(ctx, task.horizon, task.seasonality)
            naive.append(to_predictions(nq, nq[:, 4, :], window, task.quantile_levels))
            shutil.rmtree(work, ignore_errors=True)
        summ = task.evaluation_summary(preds, model_name="credentia", inference_time_s=secs,
                                       extra_info={"period": period})
        ref = task.evaluation_summary(naive, model_name="seasonal_naive_point")
        summ.update({"SQL_snaive": ref["SQL"], "MASE_snaive": ref["MASE"], "split": a.split})
        print(json.dumps({k: summ[k] for k in ("task_name", "SQL", "MASE", "SQL_snaive", "MASE_snaive",
                                               "inference_time_s", "num_forecasts")}), file=sys.stderr, flush=True)
        row = pd.DataFrame([{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in summ.items()}])
        if path.exists():  # rewrite with the union of columns (rows may add columns)
            row = pd.concat([pd.read_csv(path), row], ignore_index=True)
        row.to_csv(path, index=False)
    print(f"{a.name}: {len(tasks)} tasks in {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
