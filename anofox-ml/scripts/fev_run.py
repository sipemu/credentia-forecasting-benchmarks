"""anofox_ml's global LightGBM on fev-bench: one model per task.

Per task: the rows before the first cutoff of the split (window 0's past) train one global model
(mlcore: features.sql, train.sql); every window is forecast from its own context and the known
covariates of its horizon. Multivariate targets are separate series (fev's as_univariate=True).
Windows and scores are fev's (task.iter_windows, task.evaluation_summary); the validation split is
credentia's (fev-bench/scripts/run.py validation_task, fewer windows where the history is short).

  validation (the feature-group search; every candidate on the same features):
    fev_run.py --split validation --name s1 --candidates '[["base","lags"], ...]'
  test (once, the frozen choice):
    fev_run.py --split test --name test --choices ../fev-bench/frozen_choices.json

Writes ../fev-bench/runs/<name>/results.csv: per task and candidate fev's summary (SQL, MASE, WQL,
...) and the seasonal naive's on the same windows.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "fev-bench" / "scripts"))
import run as R  # noqa: E402  (sets HF_HOME, imports fev)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(HERE))
import mlcore  # noqa: E402

fev = R.fev
OUT = HERE.parent / "fev-bench" / "runs"


def METRICS(task):
    from fev.metrics import get_metric
    return [get_metric(m) for m in [task.eval_metric] + task.extra_metrics]
AGE_CAP_CTX = 1100  # forecast contexts keep at least this many rows (features read at most ~2 * w_long)


def covariates(task, df: pd.DataFrame) -> list[str]:
    return [c for c in task.known_dynamic_columns if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]


def panels(task, wins):
    """train: window 0's past; fc: per window the context tail and the future rows."""
    past0, _, _ = fev.convert_input_data(wins[0], adapter="nixtla", as_univariate=True)
    cov = covariates(task, past0)
    w = mlcore.windows(task.seasonality)
    keep = max(AGE_CAP_CTX, 2 * w["w_long"], 4 * w["p"] + 2, 2 * w["w_mid"], w["W_ts"]) + 5

    def frame(df, uid_prefix=""):
        d = pd.DataFrame({"uid": uid_prefix + df["unique_id"].astype(str), "ts": pd.to_datetime(df["ds"]),
                          "y": pd.to_numeric(df["y"], errors="coerce").astype(float) if "y" in df else np.nan})
        for j, c in enumerate(cov):
            d[f"c{j}"] = pd.to_numeric(df[c], errors="coerce").astype(float).to_numpy()
        return d

    train = frame(past0)
    train["ctx"] = True
    train["t"] = train.groupby("uid", sort=False).cumcount()
    train = mlcore.cap_history(train, task.seasonality, task.horizon)
    fcs, order = [], []
    for k, window in enumerate(wins):
        past, future, _ = fev.convert_input_data(window, adapter="nixtla", as_univariate=True)
        p = frame(past, f"{k}|")
        p["t"] = p.groupby("uid", sort=False).cumcount()
        p["ctx"] = True
        f = frame(future.assign(y=np.nan), f"{k}|")
        f["ctx"] = False
        f["t"] = p.groupby("uid", sort=False)["t"].max().reindex(f["uid"]).to_numpy() + f.groupby("uid", sort=False).cumcount() + 1
        p = p[p["t"] > p.groupby("uid", sort=False)["t"].transform("max") - keep]
        fcs.append(pd.concat([p, f], ignore_index=True))
        order.append((window, list(dict.fromkeys(p["uid"])),
                      [g["y"].to_numpy(dtype=float) for _, g in past.groupby("unique_id", sort=False)]))
    return train, pd.concat(fcs, ignore_index=True), cov, order


def naive_fill(q: np.ndarray, ctx: list[np.ndarray], H: int, season: int) -> tuple[np.ndarray, int]:
    """Series without a model forecast (fewer than 3 observations): the seasonal naive."""
    miss = np.isnan(q).any(axis=(1, 2))
    if miss.any():
        nq = R.seasonal_naive([ctx[i] for i in np.where(miss)[0]], H, season)
        q[miss] = nq
    return q, int(miss.sum())


def run_task(task, candidates: list[list[str]], tag: str, threads: int = 16) -> list[dict]:
    task.load_full_dataset()
    wins = list(task.iter_windows())
    t0 = time.time()
    train, fc, cov, order = panels(task, wins)
    con = mlcore.connect(threads=threads, memory="10GB")
    mlcore.PARAMS["n_jobs"] = threads
    allg = sorted({g for c in candidates for g in mlcore.parse(c)[1]}, key=mlcore.GROUPS.index)
    info = mlcore.build(con, train, fc, task.seasonality, task.horizon, len(cov), allg)
    info["build_total_s"] = round(time.time() - t0, 1)
    naive = []
    for window, uids, ctx in order:
        nq = R.seasonal_naive(ctx, task.horizon, task.seasonality)
        naive.append(R.to_predictions(nq, nq[:, 4, :], window, task.quantile_levels))
    ref = task.evaluation_summary(naive, model_name="seasonal_naive_point")
    ref_w = [win.compute_metrics(pr, METRICS(task), task.seasonality, task.quantile_levels)
             for (win, _, _), pr in zip(order, naive)]
    rows, memo = [], {}
    empty = {g for g in ("seas", "cov", "covd") if (g == "seas" and mlcore.windows(task.seasonality)["p"] <= 1)
             or (g in ("cov", "covd") and not cov)}
    for c in candidates:
        key, cand, opt = mlcore.parse(c)
        # a group without columns here changes nothing
        eff = (tuple(g for g in cand if g not in empty), json.dumps(opt, sort_keys=True))
        if eff in memo:
            rows.append({**memo[eff], "candidate": key, "same_as": memo[eff]["candidate"]})
            continue
        t1 = time.time()
        res = mlcore.fit(con, list(eff[0]), task.horizon, info, opt=opt)
        out = mlcore.compose(res, task.horizon, info["nonneg"])
        # v2: the model's quantiles mixed with the seasonal naive's, weight w on the model: w = 1
        # (the model), the weights in opt["blends"] (scored as '<key>@<w>'), or the frozen per-task
        # weight opt["mix"][task] (test)
        ws = [opt.get("mix", {}).get(task.task_name, opt.get("mix_default", 1.0))] + list(opt.get("blends", []))
        preds, nfill = {w: [] for w in ws}, 0
        for window, uids, ctx in order:
            q, nf = naive_fill(mlcore.cube(out, uids, task.horizon), ctx, task.horizon, task.seasonality)
            nq = R.seasonal_naive(ctx, task.horizon, task.seasonality)
            nfill += nf
            for w in ws:
                qq = w * q + (1 - w) * nq
                preds[w].append(R.to_predictions(qq, qq[:, 4, :], window, task.quantile_levels))
        secs = time.time() - t1
        for i, w in enumerate(ws):
            summ = task.evaluation_summary(preds[w], model_name="anofox_ml", training_time_s=info["build_total_s"],
                                           inference_time_s=secs)
            # per-window metrics (the summary is their mean): to check choices across windows
            pw = [win.compute_metrics(pr, METRICS(task), task.seasonality, task.quantile_levels)
                  for (win, _, _), pr in zip(order, preds[w])]
            summ.update({"candidate": key if i == 0 else f"{key}@{w}", "mix": w,
                         "SQL_windows": json.dumps([m.get("SQL") for m in pw]),
                         "WQL_windows": json.dumps([m.get("WQL") for m in pw]), "SQL_snaive": ref["SQL"],
                         "MASE_snaive": ref["MASE"], "WQL_snaive": ref["WQL"],
                         "SQL_snaive_windows": json.dumps([m.get("SQL") for m in ref_w]),
                         "WQL_snaive_windows": json.dumps([m.get("WQL") for m in ref_w]),
                         "split": tag, "best_trees": res["best"],
                         "fit_s": res["fit_s"], "naive_filled": nfill, "covariates": json.dumps(cov), **info,
                         "objective": json.dumps(mlcore.objective(info)["objective"])})
            print(json.dumps({k: summ[k] for k in ("task_name", "candidate", "SQL", "SQL_snaive", "MASE", "best_trees",
                                                   "fit_s", "train_rows")}), file=sys.stderr, flush=True)
            rows.append(summ)
            if i == 0:
                memo[eff] = summ
    con.close()
    return rows


def one_task(job) -> list[dict]:
    """A task's candidates (in a worker process): validation with fewer windows where the history is
    short (as credentia's run_bss.py), or the test windows."""
    task, todo, split, threads = job
    try:
        return _one_task(task, todo, split, threads)
    except Exception:  # logged; the task is retried by the next run with the same --name
        print(f"{task.task_name}: FAILED\n{traceback.format_exc()}", file=sys.stderr, flush=True)
        return []


def _one_task(task, todo, split, threads) -> list[dict]:
    if split == "test":
        return run_task(task, todo, "test", threads)
    for v in range(min(R.VAL_WINDOWS, task.num_windows), 0, -1):
        try:
            rows = run_task(R.validation_task(task, v), todo, "validation", threads)
            for r in rows:
                r["validation_windows"] = v
            return rows
        except ValueError as e:
            if "too short" not in str(e) and "too few rows" not in str(e):
                raise
            print(f"{task.task_name}: {v} validation windows: {e}", file=sys.stderr, flush=True)
    # no room for validation windows (rossmann_1W in credentia's run)
    return [{"task_name": task.task_name, "candidate": c, "SQL": None, "validation_windows": 0} for c in [mlcore.parse(x)[0] for x in todo]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["validation", "test"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--candidates", default=None, help="JSON list of feature-group lists (validation)")
    ap.add_argument("--choices", default=None, help="frozen_choices.json (test)")
    ap.add_argument("--workers", type=int, default=4, help="tasks in parallel")
    ap.add_argument("--threads", type=int, default=4, help="DuckDB and LightGBM threads per task")
    a = ap.parse_args()
    if a.split == "test":
        if not a.choices:
            sys.exit("the test run needs the frozen choices")
        ch = json.loads(Path(a.choices).read_text())
        candidates = [ch["candidate"] if "candidate" in ch else ch["groups"]]
    else:
        candidates = json.loads(a.candidates)
    out = OUT / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps({**vars(a), "R_MAIN": mlcore.R_MAIN, "R_CAL": mlcore.R_CAL,
                                                   "H_SAMPLE": mlcore.H_SAMPLE, "MAX_TREES": mlcore.MAX_TREES,
                                                   "PARAMS": mlcore.PARAMS}, indent=1))
    path = out / "results.csv"
    done = set()
    if path.exists():
        prev = pd.read_csv(path)
        done = set(zip(prev["task_name"], prev["candidate"]))
    bench = fev.Benchmark.from_yaml(str(R.TASKS))
    tasks = [t for t in bench.tasks if a.tasks == "all" or t.task_name in a.tasks.split(",")]
    t0 = time.time()
    jobs = []
    for task in tasks:
        todo = [c for c in candidates if (task.task_name, mlcore.parse(c)[0]) not in done]
        if todo:
            jobs.append((task, todo, a.split, a.threads))
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
        for rows in pool.imap_unordered(one_task, jobs):
            if not rows:
                continue
            df = pd.DataFrame([{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()}
                               for r in rows])
            if path.exists():  # rewrite with the union of columns
                df = pd.concat([pd.read_csv(path), df], ignore_index=True)
            df.to_csv(path, index=False)
    print(f"{a.name}: {len(tasks)} tasks in {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
