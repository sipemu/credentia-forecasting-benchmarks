"""anofox_ml's global LightGBM on FETS: one model per horizon (96 / 192 / 288 rows) over the 30
exported series, forecasting every context (672 / 2,000 / 8,000) and shift.

Windows, data and weather are credentia's FETS harness (fets/scripts/cli_run.py: Series, the
window cut `origin = n - shift - h`, context min(ctx, origin), weather from `raw_weather`: the
historical forecast in the context, the ECMWF run of an evaluation shift in the horizon,
interpolated between full hours). The model is trained on each series' history before the first
origin of the split (from its weather start, as credentia's BART) with the historical-forecast
weather, the holiday flag and the calendar; features read at most ~1,000 rows, so one model per
horizon serves all three contexts (the context limits what each forecast sees).

  development split (FETS README: shifts 8100, 7400, 6700, 6000), the feature-group search:
    fets_run.py --split dev --name s1 --candidates '[[...], ...]'
  evaluation windows (35 shifts 5500 .. 1012), once:
    fets_run.py --split eval --name eval --choices ../fets/frozen_choices.json
    -> ../fets/runs/eval/anofox_ml.csv for fets/scripts/score.py

Writes ../fets/runs/<name>/results.csv: per candidate and window NRMSE, nCRPS, snaive_NRMSE.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
FETS = REPO / "fets"
sys.path.insert(0, str(FETS / "scripts"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402

import cli_run  # noqa: E402  (Series)
import score as fscore  # noqa: E402  (metrics)

sys.path.insert(0, str(HERE))
import mlcore  # noqa: E402

OUT = HERE.parent / "fets" / "runs"
EXPORT = FETS / "export"
SHIFTS = {"dev": [8100, 7400, 6700, 6000], "eval": list(range(5500, 1000, -132))}
CTXS, HS = (672, 2000, 8000), (96, 192, 288)
P_WINDOWS = 96  # window lengths of the features: one day of 15-minute rows
SERIES: list[str] = []
# the series' index as one more covariate (FETS' 30 series are unrelated; a development choice)
SERIES_ID = os.environ.get("ANOFOX_FETS_ID", "0") == "1"
KEEP = 1100     # forecast rows read at most this many context rows (features need < 1,000)


def series_ids() -> list[str]:
    man = json.load(open(FETS / "prepared" / "manifest.json"))
    return [m["id"] for m in man if (EXPORT / f"{m['id']}.csv").exists()]


def weather_names(sid: str) -> list[str]:
    p = EXPORT / f"{sid}.weather.csv"
    if not p.exists():
        return []
    h = pl.read_csv(p, n_rows=1).columns
    return h + [x for c in h if c.startswith("ws_") for x in (f"{c}^2", f"min({c},15)^3")]


def local_ts(s) -> np.ndarray:
    return (pd.to_datetime(s.epoch, unit="m", utc=True).tz_convert("Europe/Berlin").tz_localize(None).to_numpy())


def frame(s, sid, uid, start, ctx, h, shift, cov_names, names, p, ts):
    n = ctx + h
    d = {"uid": np.full(n, uid, dtype=object), "t": np.arange(start, start + n), "ts": ts[start:start + n],
         "y": np.concatenate([s.y[start:start + ctx], np.full(h, np.nan)]), "p": np.full(n, p),
         "ctx": np.arange(n) < ctx}
    w = s.raw_weather(start, ctx, h, shift)
    for j, c in enumerate(cov_names):
        d[f"c{j}"] = np.full(n, np.nan)
    if w is not None:
        for k, nm in enumerate(names):
            d[f"c{cov_names.index(nm)}"] = w[:, k]
    d[f"c{cov_names.index('holiday')}"] = s.holiday[start:start + n]
    if "series_id" in cov_names:
        d[f"c{cov_names.index('series_id')}"] = np.full(n, float(sorted(SERIES).index(sid)))
    return pd.DataFrame(d)


def run_h(h, split, candidates, sers, cov_names, threads):
    """One model per candidate for horizon h: rows per (candidate, series, ctx, shift, step)."""
    t0 = time.time()
    shifts = SHIFTS[split]
    train, fc, meta = [], [], {}
    for sid, (s, names, p, ts) in sers.items():
        o0 = s.n - max(shifts) - h
        start = max(s.wxstart if s.weather is not None else 0, 0)
        train.append(frame(s, sid, sid, start, o0 - start, 0, None, cov_names, names, p, ts))
        for ctx in CTXS:
            for sh in shifts:
                origin = s.n - sh - h
                c = min(ctx, origin)
                cc = min(c, KEEP)
                uid = f"{ctx}|{sh}|{sid}"
                fc.append(frame(s, sid, uid, origin - cc, cc, h, sh if split == "eval" else None, cov_names, names, p, ts))
                meta[uid] = (sid, ctx, sh, origin, c)
    train = mlcore.cap_history(pd.concat(train, ignore_index=True), P_WINDOWS, h)
    fc = pd.concat(fc, ignore_index=True)
    con = mlcore.connect(threads=threads, memory="20GB")
    mlcore.PARAMS["n_jobs"] = threads
    allg = sorted({g for c in candidates for g in mlcore.parse(c)[1]}, key=mlcore.GROUPS.index)
    info = mlcore.build(con, train, fc, P_WINDOWS, h, len(cov_names), allg, per_series_p=True)
    info["build_total_s"] = round(time.time() - t0, 1)
    out = {}
    for c in candidates:
        key, cand, opt = mlcore.parse(c)
        res = mlcore.fit(con, cand, h, info, opt=opt)
        q = mlcore.compose(res, h, info["nonneg"])
        q = q.sort_values(["uid", "h"])
        out[key] = (q, res)
        print(json.dumps({"h": h, "candidate": key, "best_trees": res["best"], "fit_s": res["fit_s"],
                          "train_rows": res["train_rows"], **{k: info[k] for k in ("build_total_s", "nonneg")}}),
              file=sys.stderr, flush=True)
    con.close()
    return out, meta, info


def long_rows(q: pd.DataFrame, meta: dict, sers: dict, h: int) -> pd.DataFrame:
    """score.py's format: one row per step."""
    parts = []
    for uid, g in q.groupby("uid", sort=False):
        sid, ctx, sh, origin, c = meta[uid]
        s = sers[sid][0]
        q1, q5, q9 = (g[k].to_numpy() for k in ("0.1", "0.5", "0.9"))
        parts.append(pd.DataFrame({"series": sid, "context_length": ctx, "horizon": h, "shift": sh,
                                   "step": np.arange(h), "y": s.y[origin:origin + h], "mean": q5,
                                   "sd": (q9 - q1) / 2.5631, "q0.1": q1, "q0.5": q5, "q0.9": q9, "error": None}))
    return pd.concat(parts, ignore_index=True)


def window_scores(fc: pd.DataFrame, sers: dict) -> pd.DataFrame:
    rows = []
    for (sid, ctx, h, sh), g in fc.groupby(["series", "context_length", "horizon", "shift"], sort=False):
        s = sers[sid][0]
        n = s.n - sh
        c = min(ctx, n - h)
        m = fscore.metrics(g["y"].to_numpy(), g[["q0.1", "q0.5", "q0.9"]].to_numpy(), s.y[n - h - c:n - h],
                           g["mean"].to_numpy())
        rows.append({"series": sid, "context_length": ctx, "horizon": h, "shift": sh, "NRMSE": m[0], "MASE": m[1],
                     "nCRPS": m[2], "PICP": m[3], "snaive_NRMSE": m[4]})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev", "eval"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--candidates", default=None)
    ap.add_argument("--choices", default=None)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--hs", default="96,192,288")
    a = ap.parse_args()
    if a.split == "eval":
        if not a.choices:
            sys.exit("the evaluation run needs the frozen choices")
        ch = json.loads(Path(a.choices).read_text())
        candidates = [ch["candidate"] if "candidate" in ch else ch["groups"]]
    else:
        candidates = json.loads(a.candidates)
    out = OUT / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps({**vars(a), "R_MAIN": mlcore.R_MAIN, "R_CAL": mlcore.R_CAL,
                                                   "H_SAMPLE": mlcore.H_SAMPLE, "MAX_TREES": mlcore.MAX_TREES,
                                                   "PARAMS": mlcore.PARAMS}, indent=1))
    ids = series_ids()
    sers = {}
    for sid in ids:
        s = cli_run.Series(EXPORT, sid)
        sers[sid] = (s, weather_names(sid), s.spd(0, min(s.n, 5000)), local_ts(s))
    SERIES[:] = ids
    cov_names = sorted({nm for v in sers.values() for nm in v[1]}) + ["holiday"] + (["series_id"] if SERIES_ID else [])
    path = out / "results.csv"
    done = set(pd.read_csv(path)[["candidate", "horizon"]].itertuples(index=False, name=None)) if path.exists() else set()
    for h in [int(x) for x in a.hs.split(",")]:
        todo = [c for c in candidates if (mlcore.parse(c)[0], h) not in done]
        if not todo:
            continue
        res, meta, info = run_h(h, a.split, todo, sers, cov_names, a.threads)
        for cand, (q, r) in res.items():
            fc = long_rows(q, meta, sers, h)
            if a.split == "eval":
                fpath = out / "anofox_ml.csv"
                fc.to_csv(fpath, mode="a", header=not fpath.exists(), index=False)
            sc = window_scores(fc, sers).assign(candidate=cand, best_trees=r["best"], fit_s=r["fit_s"],
                                                train_rows=r["train_rows"])
            sc.to_csv(path, mode="a", header=not path.exists(), index=False)


if __name__ == "__main__":
    main()
