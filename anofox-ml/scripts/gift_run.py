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
import os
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
BATCH = int(os.environ.get("ANOFOX_BATCH", 3000))  # forecast windows per feature batch (one batch on the 30 validation windows)


def timestamps(start, n: int) -> np.ndarray:
    return pd.period_range(start, periods=n, freq=start.freq).to_timestamp().to_numpy()


def train_panel(cfg: gift.Config, p: int):
    """Every series before its first window cutoff of the split (positions since its start)."""
    series = {e["item_id"]: e for e in cfg.ds.gluonts_dataset}
    if len(series) != len(cfg.ds.gluonts_dataset):
        raise ValueError("item ids are not unique")
    h = cfg.h
    back = h * cfg.ds.windows + (h * cfg.windows if cfg.split == "validation" else 0)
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
                          "y": np.concatenate(y), "ctx": True})
    return mlcore.cap_history(train, p, h), series, first


def fc_panel(cfg: gift.Config, p: int, series: dict, first: dict, idx: range):
    """The selected windows idx (uid '<window>|<item>'): the context tail and the h future steps."""
    h = cfg.h
    w = mlcore.windows(p)
    keep = max(AGE_CAP_CTX, 2 * w["w_long"], 4 * w["p"] + 2, 2 * w["w_mid"], w["W_ts"]) + 5
    uid, t, ts, y, order, cx = [], [], [], [], [], []
    for i in idx:
        inp = cfg.pairs[i][0]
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
        cx.append(np.arange(n) < len(ctx))
        order.append(u)
    fc = pd.DataFrame({"uid": np.concatenate(uid), "t": np.concatenate(t), "ts": np.concatenate(ts),
                       "y": np.concatenate(y), "ctx": np.concatenate(cx)})
    return fc, order


def fold_score(cfg: gift.Config, q: np.ndarray, f: int) -> dict:
    """gift.py's scores on the windows i with i % 3 == f."""
    pairs, idx = cfg.pairs, [i for i in range(len(cfg.pairs)) if i % 3 == f]
    if not idx:  # fewer than 3 windows
        return {"CRPS": float("nan"), "MASE": float("nan")}
    try:
        cfg.pairs = [pairs[i] for i in idx]
        return cfg.score(q[idx])
    finally:
        cfg.pairs = pairs


def naive_fill(q: np.ndarray, cfg: gift.Config, nq: np.ndarray) -> tuple[np.ndarray, int]:
    """Windows without a model forecast: the seasonal naive (gift.py's)."""
    miss = ~np.isfinite(q).all(axis=(1, 2))
    q[miss] = nq[miss]
    return q, int(miss.sum())


def run_config(name, term, ckey, split, sample, candidates, threads) -> list[dict]:
    t0 = time.time()
    cfg = gift.Config(name, term, split).select(sample)
    p = period_of(cfg.freq, None)
    train, series, first = train_panel(cfg, p)
    batches = [range(i, min(i + BATCH, len(cfg.pairs))) for i in range(0, len(cfg.pairs), BATCH)]
    if len(batches) > 1 and len(candidates) > 1:
        raise ValueError("several forecast batches need a single candidate")
    fc, order = fc_panel(cfg, p, series, first, batches[0])
    con = mlcore.connect(threads=threads, memory="10GB")
    mlcore.PARAMS["n_jobs"] = threads
    allg = sorted({g for c in candidates for g in mlcore.parse(c)[1]}, key=mlcore.GROUPS.index)
    info = mlcore.build(con, train, fc, p, cfg.h, 0, allg)
    info["build_total_s"] = round(time.time() - t0, 1)
    nq = gift.seasonal_naive_quantiles(cfg)
    sn = cfg.score(nq)
    rows, memo = [], {}
    empty = {"cov", "covd"} | ({"seas"} if p <= 1 else set())
    for c in candidates:
        key, cand, opt = mlcore.parse(c)
        # a group without columns here changes nothing
        eff = (tuple(g for g in cand if g not in empty), json.dumps(opt, sort_keys=True))
        if eff in memo:
            rows.append({**memo[eff], "candidate": key, "same_as": memo[eff]["candidate"]})
            continue
        t1 = time.time()
        res = mlcore.fit(con, list(eff[0]), cfg.h, info, opt=opt)
        outs, orders = [mlcore.compose(res, cfg.h, info["nonneg"])], list(order)
        for b in batches[1:]:  # test splits with many windows: the same model, batch by batch
            fcb, ob = fc_panel(cfg, p, series, first, b)
            mlcore.features_fc(con, fcb, p, cfg.h, 0, list(eff[0]))
            outs.append(mlcore.compose(mlcore.predict(con, list(eff[0]), res), cfg.h, info["nonneg"]))
            orders += ob
        q, nfill = naive_fill(mlcore.cube(pd.concat(outs, ignore_index=True), orders, cfg.h), cfg, nq.copy())
        # v2: mixed with the seasonal naive's quantiles (weight w on the model; see fev_run.py)
        # v3: post-processing variants (w, k): weight w on the model against the seasonal naive and a
        # width factor k on the quantiles around the median; the first is the candidate itself
        main = (opt.get("mix", {}).get(ckey, opt.get("mix_default", 1.0)),
                opt.get("kappa", {}).get(ckey, opt.get("kappa_default", 1.0)))
        ws = [main] + [(w, 1.0) for w in opt.get("blends", [])] + [tuple(v) for v in opt.get("post", [])]
        for i, (w, kap) in enumerate(ws):
            qm = q[:, 4:5, :]
            qq = w * (qm + kap * (q - qm)) + (1 - w) * nq
            if info["nonneg"]:
                qq = np.maximum(qq, 0)
            sc = cfg.score(qq)
            if split == "validation":  # v2: scores on 3 folds of the windows, to check choices across them
                sc.update({f"{m}_folds": json.dumps([fold_score(cfg, qq, f)[m] for f in range(3)]) for m in ("CRPS", "MASE")})
                sc.update({f"{m}_snaive_folds": json.dumps([fold_score(cfg, nq, f)[m] for f in range(3)]) for m in ("CRPS", "MASE")})
            row = {"config": ckey, "candidate": key if i == 0 else (f"{key}@{w}" if kap == 1.0 else f"{key}@{w}k{kap}"),
                   "mix": w, "kappa": kap, "split": split,
                   "windows": len(cfg.pairs), "h": cfg.h, "period": p, **sc, "MASE_snaive": sn["MASE"],
                   "CRPS_snaive": sn["CRPS"], "best_trees": res["best"], "inner_rows": res["inner_rows"],
                   "fit_s": res["fit_s"], "forecast_s": round(time.time() - t1, 1), "naive_filled": nfill, **info,
                   "objective": json.dumps(mlcore.objective(info)["objective"])}
            print(json.dumps({k: row[k] for k in ("config", "candidate", "MASE", "CRPS", "MASE_snaive", "CRPS_snaive",
                                                  "best_trees", "fit_s", "train_rows")}), file=sys.stderr, flush=True)
            rows.append(row)
            if i == 0:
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
        ch = json.loads(Path(a.choices).read_text())
        candidates = [ch["candidate"] if "candidate" in ch else ch["groups"]]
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
        todo = [c for c in candidates if (key, mlcore.parse(c)[0]) not in done]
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
