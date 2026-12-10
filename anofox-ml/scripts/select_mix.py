"""v2: the weight of the model against the seasonal naive, per task (fev-bench) or configuration
(GIFT-Eval), chosen on the validation windows, and an honest estimate of the rule by
leave-one-window-out (choose on the other windows, score the left-out one).

fev: results.csv of fev_run.py with per-window SQL (WQL where SQL is undefined) for the model
('<key>') and its blends ('<key>@<w>'); the naive is weight 0.

  select_mix.py fev ../fev-bench/runs/v2c/results.csv level_x2 [--write ../fev-bench/mix_v2.json]
"""
import argparse
import json

import numpy as np
import pandas as pd


def per_window(path: str, key: str, bench: str = "fev", configs=None) -> dict:
    """task -> (weights, array windows x weights of ratio to the naive). GIFT-Eval: CRPS on 3 folds
    of the 30 validation windows (gift_run.py) instead of single windows."""
    d = pd.read_csv(path)
    d = d[d["candidate"].astype(str).str.split("@").str[0] == key]
    out = {}
    if bench == "gift":
        if "kappa" in d:  # v3: post variants with a width factor are not weights
            d = d[d["kappa"].fillna(1.0) == 1.0]
        if configs is not None:
            d = d[d["config"].isin(configs)]
        for cfg, g in d.groupby("config"):
            num = np.array([json.loads(v) for v in g["CRPS_folds"]], dtype=float)
            den = np.array(json.loads(g["CRPS_snaive_folds"].iloc[0]), dtype=float)
            ws = list(g["mix"].astype(float)) + [0.0]
            r = np.vstack([num / den, np.ones(len(den))]).T
            if np.isfinite(r).all() and (r > 0).all():
                out[cfg] = (ws, r)
        return out
    for task, g in d.groupby("task_name"):
        sql = [json.loads(v) for v in g["SQL_windows"]]
        crit = "SQL" if all(np.isfinite(np.array(x, dtype=float)).all() for x in sql) else "WQL"
        num = np.array([json.loads(v) for v in g[f"{crit}_windows"]], dtype=float)  # weights x windows
        den = np.array(json.loads(g[f"{crit}_snaive_windows"].iloc[0]), dtype=float)
        ws = list(g["mix"].astype(float)) + [0.0]
        r = np.vstack([num / den, np.ones(len(den))]).T  # windows x weights
        if np.isfinite(r).all():
            out[task] = (ws, r)
    return out


def rules(pw: dict, w_global: float):
    """Geometric means over tasks of the per-task mean ratio: in-sample and leave-one-window-out."""
    res = {}
    gidx = lambda ws: ws.index(w_global)  # noqa: E731
    for name in ("model", "global", "per_task", "per_task_margin"):
        ins, loo = [], []
        for task, (ws, r) in pw.items():
            def choose(rr):
                m = np.log(rr).mean(0)
                if name == "model":
                    return ws.index(1.0)
                if name == "global":
                    return gidx(ws)
                if name == "per_task":
                    return int(m.argmin())
                j = int(m.argmin())  # per task, only if it beats the global weight in every window
                return j if (rr[:, j] < rr[:, gidx(ws)]).all() else gidx(ws)
            ins.append(r[:, choose(r)].mean())
            if len(r) > 1:
                loo.append(np.mean([r[k, choose(np.delete(r, k, 0))] for k in range(len(r))]))
            else:
                loo.append(r[0, gidx(ws) if name != "model" else ws.index(1.0)])
        res[name] = (float(np.exp(np.log(ins).mean())), float(np.exp(np.log(loo).mean())))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    ap.add_argument("path")
    ap.add_argument("key")
    ap.add_argument("--write", default=None)
    ap.add_argument("--rule", default=None)
    ap.add_argument("--w-global", type=float, default=None)
    ap.add_argument("--configs", default=None, help="JSON file and key (file.json:key) of the configurations to use")
    a = ap.parse_args()
    cf = None
    if a.configs:
        f, k = a.configs.split(":")
        cf = json.load(open(f))[k]
    pw = per_window(a.path, a.key, a.bench, cf)
    ws0 = next(iter(pw.values()))[0]
    for wg in ws0:
        print(f"global weight {wg}:", {k: tuple(round(x, 4) for x in v) for k, v in rules(pw, wg).items()})
    if a.write:
        out = {}
        for task, (ws, r) in pw.items():
            m = np.log(r).mean(0)
            g = ws.index(a.w_global)
            j = int(m.argmin()) if len(r) > 1 else g  # one window: not checkable, the global weight
            if a.rule == "per_task_margin":
                j = j if (r[:, j] < r[:, g]).all() else g
            elif a.rule == "global":
                j = g
            out[task] = ws[j]
        json.dump(out, open(a.write, "w"), indent=1)
        print(pd.Series(out).value_counts().to_dict())
