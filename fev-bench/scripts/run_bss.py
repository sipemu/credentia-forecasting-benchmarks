"""The FETS model (common/bartss.py) on fev-bench, credentia command line only:
BART on calendar features and the task's known covariates (numeric
`known_dynamic_columns`: weather, load forecasts, prices, promotions,
holidays) per series, fitted once on the rows before the split's first
cutoff; the AR(1) + Fourier state space on its residuals; per task the
choice of BART on/off, transform and width factor kappa by SQL (WQL where
SQL is undefined) on the validation windows (run.py's validation_task), frozen for the test run.

  run_bss.py --split validation --name bss01
  run_bss.py --split test --name final --choices runs/bss01/choices.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import run as R  # noqa: E402  (sets HF_HOME, imports fev)

sys.path.insert(0, str(R.HERE.parent / "common"))
import bartss  # noqa: E402
import credentia_cli  # noqa: E402

fev = R.fev
KAPPAS = [round(0.2 + 0.1 * i, 1) for i in range(19)]  # 0.2 .. 2.0
DEFAULT = {"bart": False, "transform": "none", "kappa": 1.0}  # tasks without room for a validation window


def covariates(task, df: pd.DataFrame) -> list[str]:
    return [c for c in task.known_dynamic_columns if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]


def features(task, df: pd.DataFrame, cov: list[str]) -> dict[str, np.ndarray]:
    X = bartss.calendar(pd.DatetimeIndex(df["ds"]), task.freq)
    for j, c in enumerate(cov):  # safe names: covariates like "Generation forecast" have spaces
        X[f"x{j}"] = df[c].to_numpy(dtype=float)
    return X


def load_windows(task, max_context):
    """Per window: [(unique_id, context y, context rows, future rows)] in fev's univariate order."""
    out = []
    for window in task.iter_windows():
        past, future, _ = fev.convert_input_data(window, adapter="nixtla", as_univariate=True)
        fut = {k: g for k, g in future.groupby("unique_id", sort=False)}
        rows = []
        for uid, g in past.groupby("unique_id", sort=False):
            g = g.tail(max_context)
            rows.append((uid, g["y"].to_numpy(dtype=float), g, fut[uid]))
        out.append((window, rows))
    return out


def bart_all(task, wins, a, work: Path, first_past: pd.DataFrame):
    """BART per series: fitted on its rows before the first cutoff (window 0's
    past), predicted on every window's context and horizon rows at once."""
    cov = covariates(task, first_past)
    jobs, keys, spans = [], [], []
    hist = {k: g for k, g in first_past.groupby("unique_id", sort=False)}
    by_uid = [{u: (ctx, fut) for (u, _, ctx, fut) in rows} for _, rows in wins]
    for uid, g in hist.items():
        g = g.tail(a.train_rows)
        pieces, span, n = [], [], 0
        for w, d in enumerate(by_uid):
            if uid in d:
                ctx, fut = d[uid]
                span.append((w, n, len(ctx), len(fut)))
                pieces += [ctx, fut]
                n += len(ctx) + len(fut)
        if not pieces:
            continue
        allrows = pd.concat([g] + pieces, ignore_index=True)
        X = features(task, allrows, cov)
        y = np.concatenate([g["y"].to_numpy(dtype=float), np.full(len(allrows) - len(g), np.nan)])
        jobs.append((y, X, len(g), slice(len(g), len(allrows))))
        keys.append(uid)
        spans.append(span)
    res = bartss.bart_panel(jobs, work / "bart", n_jobs=a.jobs, train_rows=a.train_rows)
    out = {}
    for uid, span, r in zip(keys, spans, res):
        if r is None:
            continue
        f, s = r
        for (w, off, nc, nh) in span:
            out[(w, uid)] = (f[off:off + nc], f[off + nc:off + nc + nh], s[off + nc:off + nc + nh])
    return out, cov


def run_task(task, a, choice=None) -> tuple[dict, dict]:
    task.load_full_dataset()
    period = R.period_for(task, a)
    work = R.HERE / "work" / a.name / task.task_name
    wins = load_windows(task, a.max_context)
    nonneg = all(np.nanmin(y) >= 0 for _, rows in wins for (_, y, _, _) in rows if np.isfinite(y).any())
    barts, transforms = [False, True], ["none", "log"] if nonneg else ["none"]
    if choice is not None:
        barts, transforms = [choice["bart"]], [choice["transform"]]
    t0 = time.time()
    bm, cov = {}, []
    if True in barts:
        first_past, _, _ = fev.convert_input_data(wins[0][0], adapter="nixtla", as_univariate=True)
        bm, cov = bart_all(task, wins, a, work, first_past)
    t_bart = time.time() - t0
    extra = credentia_cli.cred_models(a.cred, period, work / "models", a.harmonics, a.phi)
    secs, parts = 0.0, {}
    for b in barts:
        for tr in transforms:
            per_window = []
            for w, (window, rows) in enumerate(wins):
                rc, meta = [], []
                for (uid, y, _, _) in rows:
                    fc, fh, sh = bm.get((w, uid), (None, None, None)) if b else (None, None, None)
                    r_, off = bartss.residual_contexts(y, fc, tr)
                    rc.append(np.where(np.isfinite(r_), r_, np.nan))
                    meta.append((fh, sh, off, bartss.cap_of(y)))
                q, _, s_ = credentia_cli.forecast_panel(rc, task.horizon, period, work / f"ss_{b}_{tr}_{w}",
                                                        models="none", max_origins=a.max_origins, extra=extra,
                                                        jobs=a.jobs)
                secs += s_
                per_window.append((window, q, meta))
            parts[(b, tr)] = per_window
    results = {}
    for (b, tr), per_window in parts.items():
        for k in (KAPPAS if choice is None else [choice["kappa"]]):
            preds = []
            for window, q, meta in per_window:
                qq = np.array([bartss.compose(q[i], *meta[i][:2], tr, meta[i][2], k, nonneg, meta[i][3]) for i in range(len(q))])
                preds.append(R.to_predictions(qq, qq[:, 4, :], window, task.quantile_levels))
            results[(b, tr, k)] = task.evaluation_summary(preds, model_name="credentia",
                                                          inference_time_s=secs + t_bart)
    # SQL, or WQL where SQL is undefined on the validation windows (contexts shorter
    # than its seasonal scale: favorita_*_1M, hospital, ...).
    crit = "SQL" if any(np.isfinite(r["SQL"]) for r in results.values()) else "WQL"
    best = min(results, key=lambda x: results[x][crit] if np.isfinite(results[x][crit]) else np.inf)
    summ = results[best]
    naive = []
    for window, rows in wins:
        nq = R.seasonal_naive([y for (_, y, _, _) in rows], task.horizon, task.seasonality)
        naive.append(R.to_predictions(nq, nq[:, 4, :], window, task.quantile_levels))
    ref = task.evaluation_summary(naive, model_name="seasonal_naive_point")
    summ.update({"SQL_snaive": ref["SQL"], "MASE_snaive": ref["MASE"], "split": a.split, "bart": best[0],
                 "transform": best[1], "kappa": best[2], "criterion": crit, "covariates": json.dumps(cov), "period": period,
                 "bart_seconds": round(t_bart, 1)})
    for (b, tr) in parts:
        k1 = 1.0 if (b, tr, 1.0) in results else best[2]
        summ[f"SQL_bart{int(b)}_{tr}"] = results[(b, tr, k1)]["SQL"]
    shutil.rmtree(work, ignore_errors=True)
    return summ, {"bart": best[0], "transform": best[1], "kappa": best[2]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["validation", "test"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--choices", default=None)
    ap.add_argument("--cred", default="ar_fourier")
    ap.add_argument("--harmonics", type=int, default=6)
    ap.add_argument("--phi", type=float, default=0.95)
    ap.add_argument("--max-origins", type=int, default=1)
    ap.add_argument("--max-context", type=int, default=2000)
    ap.add_argument("--train-rows", type=int, default=8000)
    ap.add_argument("--period-cap", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    if a.split == "test" and not a.choices:
        sys.exit("the test run needs a validation run's --choices")
    out = R.HERE / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps({**vars(a), "credentia": credentia_cli.version()}, indent=1))
    chosen = json.loads(Path(a.choices).read_text()) if a.choices else None
    cpath, path = out / "choices.json", out / "summaries.csv"
    choices = json.loads(cpath.read_text()) if cpath.exists() else {}
    done = set(pd.read_csv(path)["task_name"]) if path.exists() else set()
    bench = fev.Benchmark.from_yaml(str(R.TASKS))
    tasks = [t for t in bench.tasks if a.tasks == "all" or t.task_name in a.tasks.split(",")]
    t0 = time.time()
    for task in tasks:
        if task.task_name in done:
            continue
        name = task.task_name
        if a.split == "validation":
            # Fewer validation windows where the history before the test windows is
            # short; none fit (rossmann_1W): the default choice, never tuned on test data.
            for v in range(min(R.VAL_WINDOWS, task.num_windows), 0, -1):
                try:
                    summ, ch = run_task(R.validation_task(task, v), a)
                    summ["validation_windows"] = v
                    break
                except ValueError as e:
                    if "too short" not in str(e):
                        raise
            else:
                ch = dict(DEFAULT)
                summ = {"task_name": name, "SQL": None, "MASE": None, "SQL_snaive": None, "MASE_snaive": None,
                        **ch, "inference_time_s": 0.0, "validation_windows": 0}
        else:
            summ, ch = run_task(task, a, chosen[name])
        print(json.dumps({k: summ[k] for k in ("task_name", "SQL", "MASE", "SQL_snaive", "MASE_snaive", "bart",
                                               "transform", "kappa", "inference_time_s")}), file=sys.stderr, flush=True)
        choices[name] = ch
        cpath.write_text(json.dumps(choices, indent=1))
        row = pd.DataFrame([{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in summ.items()}])
        if path.exists():  # rewrite with the union of columns (rows may add columns)
            row = pd.concat([pd.read_csv(path), row], ignore_index=True)
        row.to_csv(path, index=False)
    print(f"{a.name}: {len(tasks)} tasks in {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
