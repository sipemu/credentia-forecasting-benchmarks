"""anofox_ml's global LightGBM on GIFT-Eval: one model per configuration.

Per configuration: every series' history before its first window cutoff of the split trains one
global model (mlcore: features.sql, train.sql); each window is forecast from its own context.
Windows and scores are gift-eval's (gift-eval/scripts/gift.py: Dataset, the validation split of the
last min(5, test windows) windows before the test region, 30 sampled windows per configuration,
gluonts' MASE and CRPS); the period is credentia's table (gift-eval/scripts/run.py period_of).

  validation:  gift_run.py --split validation --name s1 --candidates '[["base","lags"], ...]'
  test (once): gift_run.py --split test --name test --choices ../gift-eval/frozen_choices.json

Writes ../gift-eval/runs/<name>/results.csv: per configuration and candidate MASE, CRPS and the
seasonal naive's on the same windows.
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
sys.path.insert(0, str(REPO / "gift-eval" / "scripts"))
import gift  # noqa: E402  (sets GIFT_EVAL, imports gift_eval)
from run import period_of  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(HERE))
import mlcore  # noqa: E402

OUT = HERE.parent / "gift-eval" / "runs"
AGE_CAP_CTX = 1100  # forecast contexts keep at least this many rows (as fev_run.py)


def timestamps(start, n: int) -> np.ndarray:
    return pd.period_range(start, periods=n, freq=start.freq).to_timestamp().to_numpy()


def panels(cfg: gift.Config, p: int):
    """train: every series before its first window cutoff of the split; fc: per selected window
    (uid '<window>|<item>') the context tail and the h future steps."""
    series = {e["item_id"]: e for e in cfg.ds.gluonts_dataset}
    if len(series) != len(cfg.ds.gluonts_dataset):
        raise ValueError("item ids are not unique")
    h = cfg.h
    back = h * cfg.ds.windows + (h * cfg.windows if cfg.split == "validation" else 0)
    w = mlcore.windows(p)
    keep = max(AGE_CAP_CTX, 2 * w["w_long"], 4 * w["p"] + 2, 2 * w["w_mid"], w["W_ts"]) + 5
    uid, t, ts, y = [], [], [], []
    first = {}
    for item, e in series.items():
        full = np.asarray(e["target"], dtype=float)
        c0 = len(full) - back
        first[item] = c0
        if c0 < 1:
            continue
        uid.append(np.full(c0, item, dtype=object))
        t.append(np.arange(c0))
        ts.append(timestamps(e["start"], c0))
        y.append(full[:c0])
    train = pd.DataFrame({"uid": np.concatenate(uid), "t": np.concatenate(t), "ts": np.concatenate(ts),
                          "y": np.concatenate(y)})
    train = mlcore.cap_history(train, p, h)
    uid, t, ts, y, order, ctxs = [], [], [], [], [], []
    for i, (inp, _) in enumerate(cfg.pairs):
        e = series[inp["item_id"]]
        yc = np.asarray(inp["target"], dtype=float)
        c = (inp["start"] - e["start"]).n + len(yc)
        if c < first[inp["item_id"]]:
            raise ValueError(f"window {i} before the first cutoff")
        ctx = yc[-keep:]
        n = len(ctx) + h
        u = f"{i}|{inp['item_id']}"
        uid.append(np.full(n, u, dtype=object))
        t.append(np.arange(c - len(ctx), c + h))
        ts.append(timestamps(e["start"] + (c - len(ctx)), n))
        y.append(np.concatenate([ctx, np.full(h, np.nan)]))
        order.append(u)
        ctxs.append(yc)
    fc = pd.DataFrame({"uid": np.concatenate(uid), "t": np.concatenate(t), "ts": np.concatenate(ts),
                       "y": np.concatenate(y)})
    return train, fc, order, ctxs


def naive_fill(q: np.ndarray, cfg: gift.Config, nq: np.ndarray) -> tuple[np.ndarray, int]:
    """Windows without a model forecast: the seasonal naive (gift.py's)."""
    miss = ~np.isfinite(q).all(axis=(1, 2))
    q[miss] = nq[miss]
    return q, int(miss.sum())


def run_config(name, term, key, split, sample, candidates, threads) -> list[dict]:
    t0 = time.time()
    cfg = gift.Config(name, term, split).select(sample)
    p = period_of(cfg.freq, None)
    train, fc, order, _ = panels(cfg, p)
    con = mlcore.connect(threads=threads, memory="10GB")
    mlcore.PARAMS["n_jobs"] = threads
    allg = sorted({g for c in candidates for g in c}, key=mlcore.GROUPS.index)
    info = mlcore.build(con, train, fc, p, cfg.h, 0, allg)
    info["build_total_s"] = round(time.time() - t0, 1)
    nq = gift.seasonal_naive_quantiles(cfg)
    sn = cfg.score(nq)
    rows, memo = [], {}
    empty = {"cov"} | ({"seas"} if p <= 1 else set())
    for cand in candidates:
        cand = [g for g in mlcore.GROUPS if g in cand]
        eff = tuple(g for g in cand if g not in empty)  # a group without columns here changes nothing
        if eff in memo:
            rows.append({**memo[eff], "candidate": "+".join(cand), "same_as": memo[eff]["candidate"]})
            continue
        t1 = time.time()
        res = mlcore.fit(con, list(eff), cfg.h, info)
        out = mlcore.compose(res, cfg.h, info["nonneg"])
        q, nfill = naive_fill(mlcore.cube(out, order, cfg.h), cfg, nq.copy())
        sc = cfg.score(q)
        row = {"config": key, "candidate": "+".join(cand), "split": split, "windows": len(order), "h": cfg.h,
               "period": p, **sc, "MASE_snaive": sn["MASE"], "CRPS_snaive": sn["CRPS"], "best_trees": res["best"],
               "inner_rows": res["inner_rows"], "fit_s": res["fit_s"], "forecast_s": round(time.time() - t1, 1),
               "naive_filled": nfill, **info, "objective": json.dumps(mlcore.objective(info)["objective"])}
        print(json.dumps({k: row[k] for k in ("config", "candidate", "MASE", "CRPS", "MASE_snaive", "CRPS_snaive",
                                              "best_trees", "fit_s", "train_rows")}), file=sys.stderr, flush=True)
        rows.append(row)
        memo[eff] = row
    con.close()
    return rows


def one_config(job) -> list[dict]:
    try:
        return run_config(*job)
    except Exception:  # logged; retried by the next run with the same --name
        print(f"{job[2]}: FAILED\n{traceback.format_exc()}", file=sys.stderr, flush=True)
        return []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["validation", "test"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--configs", default="all", help="comma-separated keys (e.g. m4_hourly/H/short), or all")
    ap.add_argument("--sample", type=int, default=30, help="validation windows per configuration")
    ap.add_argument("--candidates", default=None)
    ap.add_argument("--choices", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    if a.split == "test":
        if not a.choices:
            sys.exit("the test run needs the frozen choices")
        candidates = [json.loads(Path(a.choices).read_text())["groups"]]
    else:
        candidates = json.loads(a.candidates)
    out = OUT / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps({**vars(a), "R_MAIN": mlcore.R_MAIN, "R_CAL": mlcore.R_CAL,
                                                   "H_SAMPLE": mlcore.H_SAMPLE, "MAX_TREES": mlcore.MAX_TREES,
                                                   "TRAIN_TOTAL": mlcore.TRAIN_TOTAL, "PARAMS": mlcore.PARAMS}, indent=1))
    path = out / "results.csv"
    done = set()
    if path.exists():
        prev = pd.read_csv(path)
        done = set(zip(prev["config"], prev["candidate"]))
    sample = a.sample if a.split == "validation" else None
    jobs = []
    for name, term, key in gift.configs():
        if a.configs != "all" and key not in a.configs.split(","):
            continue
        todo = [c for c in candidates if (key, "+".join(g for g in mlcore.GROUPS if g in c)) not in done]
        if todo:
            jobs.append((name, term, key, a.split, sample, todo, a.threads))
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
        for rows in pool.imap_unordered(one_config, jobs):
            if not rows:
                continue
            df = pd.DataFrame(rows)
            if path.exists():
                df = pd.concat([pd.read_csv(path), df], ignore_index=True)
            df.to_csv(path, index=False)
    print(f"{a.name}: {len(jobs)} configurations in {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
