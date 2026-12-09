"""The global LightGBM forecaster in DuckDB (anofox_ml, anofox_forecast): one model per panel.

A panel is given as two long tables with one dense row per series and step:
  train  the history before the split's first cutoff (y known up to each series' last row)
  fc     the forecast windows: per window and series (uid = '<window>|<series>') the context with y
         and the H future steps with y NaN (their timestamps and known covariates)
columns uid, t (position since the series' start), ts, y, and the covariates c0, c1, ...

features.sql builds the rows (series, origin T, h) of both, train.sql fits, calibrates and predicts;
compose() turns the predictions into the 9 quantiles 0.1 .. 0.9.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
EXT = ROOT / ".duckdb_ext"
SQL = ROOT / "sql"
GROUPS = ["base", "lags", "roll", "seas", "int", "trend", "cal", "cov", "tsf", "x2", "covd", "x3", "tsfa"]  # x2, covd: v2; x3, tsfa: v3
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

# Fixed settings (the template's hyperparameters; row caps and windows decided before any run)
R_MAIN = int(os.environ.get("ANOFOX_R_MAIN", 150_000))      # sampled training rows with origins before c - H (expected)
R_CAL = int(os.environ.get("ANOFOX_R_CAL", 50_000))        # sampled calibration rows, origins in [c - H, c) (expected)
WEIGHT = os.environ.get("ANOFOX_WEIGHT", "s")  # loss weight: s (the template) or 1
BAND = os.environ.get("ANOFOX_BAND", "d")  # conformal residuals in units of d (normalised) or of s
H_SAMPLE = int(os.environ.get("ANOFOX_H_SAMPLE", 64))  # horizons per training origin (all h at forecast time)
MAX_TREES = 500
TRAIN_TOTAL = 10_000_000  # training history: per series the last max(TRAIN_TOTAL / series, ...) steps
FALLBACK_TREES = 100  # without room for an inner validation (fewer than 50 rows)
FIRST_TREES = 250     # the inner model's first try; refitted with MAX_TREES when its best count > FIRST_TREES - 100
PARAMS = {"learning_rate": 0.05, "num_leaves": 63, "n_jobs": 16, "seed": 0}


def parse(cand) -> tuple[str, list[str], dict]:
    """A candidate: a list of groups (v1, key 'base+lags+...'), or (v2) a dict with name, groups and
    the fit options opt (see fit)."""
    if isinstance(cand, dict):
        return cand["name"], [g for g in GROUPS if g in cand["groups"]], cand.get("opt", {})
    groups = [g for g in GROUPS if g in cand]
    return "+".join(groups), groups, {}


def _sql(name: str, section: str | None = None) -> str:
    """An SQL file (or its section from '-- @<section>' to the next '-- @') without its comment lines
    (they name the {placeholders})."""
    out, cur = [], None
    for line in (SQL / name).read_text().splitlines():
        if line.startswith("-- @"):
            cur = line[4:].strip()
        elif not line.lstrip().startswith("--") and (section is None or cur == section):
            out.append(line)
    return "\n".join(out)


def connect(threads: int = 16, memory: str = "40GB") -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(config={"extension_directory": str(EXT)})
    con.execute(f"LOAD anofox_ml; LOAD anofox_forecast; SET threads={threads}; SET memory_limit='{memory}'; "
                "SET anofox_ml_max_fit_values = 2000000000; SET preserve_insertion_order = false; SET enable_progress_bar = false;")
    return con


def windows(p: int) -> dict:
    p = max(int(p), 1)
    w_mid = min(max(p, 6), 1000)
    w_long = min(max(3 * p, 24), 2000)
    return dict(p=p, w_mid=w_mid, w_long=w_long, m=p if p > 1 else 1, K=max(6, min(p, 24)),
                W_ts=min(max(2 * p, 32), 256))


def cap_history(train: pd.DataFrame, p: int, H: int) -> pd.DataFrame:
    """The most recent steps of each series' training history, at most about TRAIN_TOTAL rows in all
    (binds only for very large panels, e.g. fev's m5_1D: 30k series x 1,900 days); at least enough
    for the features of a few origins. Positions t stay absolute (since the series' start)."""
    n = train["uid"].nunique()
    w = windows(p)
    keep = max(math.ceil(TRAIN_TOTAL / max(n, 1)), 2 * w["w_long"] + 4 * w["p"] + 2 * H + 10)
    last = train.groupby("uid", sort=False)["t"].transform("max")
    return train[train["t"] > last - keep].reset_index(drop=True)


def _panel(con, df: pd.DataFrame, ncov: int, per_series_p: bool = False):
    con.register("_df", df)
    covs = "".join(f", c{j}::DOUBLE c{j}" for j in range(ncov)) + (", p::BIGINT p" if per_series_p else "")
    ctx = "ctx" in df.columns  # v2: the context rows are flagged, the cutoff is the last of them
    covs += ", ctx::BOOLEAN ctx" if ctx else ""
    con.execute(f"CREATE OR REPLACE TEMP TABLE panel AS SELECT uid::VARCHAR uid, t::BIGINT t, ts::TIMESTAMP ts, "
                f"CASE WHEN isfinite(y) THEN y END::DOUBLE y{covs} FROM _df")
    con.unregister("_df")
    con.execute("CREATE OR REPLACE TEMP TABLE cut AS SELECT uid, max(t) c" + (", any_value(p) p" if per_series_p else "")
                + " FROM panel WHERE " + ("ctx" if ctx else "y IS NOT NULL") + " GROUP BY uid")


def _fmt(p: int, H: int, ncov: int, groups: list[str], per_series_p: bool = False) -> dict:
    """The placeholders of features.sql that depend on the period and covariates."""
    w = windows(p)
    lags = ", ".join(f"lag(y, {k}) OVER (PARTITION BY uid ORDER BY t)" for k in range(1, w["K"] + 1))
    pp = "pp.p" if per_series_p else str(w["p"])
    joins = "JOIN cut pp ON pp.uid = r.uid\n  " if per_series_p else ""
    if w["p"] > 1:
        seas = "[s1.y / o.s, s2.y / o.s, list_avg([s1.y, s2.y, s3.y, s4.y]) / o.s]"
        joins += "\n  ".join(
            f"LEFT JOIN hist s{k} ON s{k}.uid = r.uid AND s{k}.t = r.t + r.h - ((r.h + {pp} - 1) // {pp} + {k - 1}) * {pp}"
            for k in range(1, 5))
        bsn = "s1.y"
        ph = f"2 * pi() * ((r.t + r.h) % {pp}) / {pp}"
        fourier = f"sin({ph}), cos({ph}), sin(2 * {ph}), cos(2 * {ph})"
    else:
        seas, bsn, fourier = "[]::DOUBLE[]", "NULL", "NULL, NULL, NULL, NULL"
    if ncov:
        joins += "\n  LEFT JOIN panel oc ON oc.uid = r.uid AND oc.t = r.t"
    return dict(n_tsfa=116, phase="{phase}", H=H, lags=lags, seasonal=seas, seasonal_joins=joins, cov=", ".join(f"yt.c{j}" for j in range(ncov)),
                covd=", ".join(f"yt.c{j} - oc.c{j}" for j in range(ncov)), bsn=bsn, fourier=fourier,
                use_tsf="true" if "tsf" in groups else "false", w_mid1=w["w_mid"] - 1, w_long1=w["w_long"] - 1,
                w_prev=w["w_mid"], w_prev2=2 * w["w_mid"] - 1, m=w["m"], W_ts=w["W_ts"], K=w["K"])


def _profile(con, p: int) -> str:
    """v3: the panel's seasonal profile from the training history (table prof: phase -> mean of
    y / the series' mean |y|); returns the phase expression (of a timestamp {ts}). The phase
    comes from the timestamp (series start at different times): epoch steps for fixed-step
    frequencies, the month for monthly and quarterly data."""
    p = max(int(p), 1)
    step = con.execute("SELECT median(d) FROM (SELECT epoch(ts) - epoch(lag(ts) OVER (PARTITION BY uid ORDER BY t)) d "
                       "FROM panel) WHERE d > 0").fetchone()[0] or 0
    if p <= 1 or not step:
        phase = "NULL::BIGINT"
    elif step < 28 * 86400:
        phase = f"(epoch({{ts}})::BIGINT // {int(round(step))}) % {p}"
    else:
        phase = f"((year({{ts}}) * 12 + month({{ts}}) - 1) // {max(1, 12 // p) if p <= 12 else 1}) % {p}"
    con.execute(f"""CREATE OR REPLACE TEMP TABLE prof AS
        SELECT {phase.format(ts='ts')} ph, avg(y / ss) v
        FROM panel JOIN cut USING (uid) JOIN (SELECT uid, avg(abs(y)) ss FROM panel GROUP BY uid) USING (uid)
        WHERE t <= c AND y IS NOT NULL AND ss > 0 GROUP BY 1""")
    global _PHASE
    _PHASE = phase
    return phase


_PHASE = "NULL::BIGINT"


def build(con, train: pd.DataFrame, fc: pd.DataFrame, p: int, H: int, ncov: int, groups: list[str],
          per_series_p: bool = False) -> dict:
    """Feature tables trx (training rows) and fcx (forecast rows). per_series_p: the panels carry a
    column p, each series' own period for the seasonal features (FETS mixes 15-, 30- and 60-minute
    series); p then only sets the window lengths."""
    sql = _sql("features.sql")
    f = _fmt(p, H, ncov, groups, per_series_p)
    info = {}
    phase = None
    for mode, df in (("train", train), ("fc", fc)):
        t0 = time.time()
        _panel(con, df, ncov, per_series_p)
        po = pc = ph = 1_000_000
        if mode == "train":
            phase = _profile(con, p)
            c = con.execute("SELECT c FROM cut").fetchnumpy()["c"].astype(float)
            hs = min(1.0, H_SAMPLE / H)
            n_main = float(np.clip(c - H - 2, 0, None).sum()) * H * hs
            n_cal = float(np.minimum(c - 2, H).clip(0).sum()) * (H + 1) / 2 * hs
            po = int(1e6 * min(1.0, R_MAIN / max(n_main, 1)))
            pc = int(1e6 * min(1.0, R_CAL / max(n_cal, 1)))
            ph = int(1e6 * hs)
            info.update(rate_main=po / 1e6, rate_cal=pc / 1e6, rate_h=ph / 1e6)
        con.execute(sql.format(mode=mode, out="trx" if mode == "train" else "fcx", po=po, pc=pc, ph=ph,
                               **{**f, "phase": phase.format(ts="yt.ts")}))
        info[f"{mode}_rows"] = con.execute(f"SELECT count(*) FROM {'trx' if mode == 'train' else 'fcx'}").fetchone()[0]
        info[f"{mode}_s"] = round(time.time() - t0, 1)
    info["nonneg"] = bool(con.execute("SELECT coalesce(min(ytarget), 0) >= 0 FROM trx").fetchone()[0])
    info["zero_share"] = float(con.execute("SELECT coalesce(avg((ytarget = 0)::INT), 0) FROM trx").fetchone()[0])
    return info


def objective(info: dict) -> dict:
    """Documented rule: Tweedie (variance power 1.2, the template's) only for non-negative training
    targets with at least 10% zeros (intermittent); else L2 on y / s."""
    if info["nonneg"] and info["zero_share"] >= 0.10:
        return {"objective": {"Tweedie": {"variance_power": 1.2}}}
    return {"objective": "Regression"}


def fit(con, groups: list[str], H: int, info: dict, max_trees: int = MAX_TREES, opt: dict | None = None) -> dict:
    """opt (v2; empty = v1): target 'level' | 'snaive' | 'last' (y / s, or its difference from the
    seasonal naive's or the last value's forecast), objective 'auto' (v1's rule) | 'l2' | 'l1' |
    'huber', params (LightGBM overrides), crit 'loss' (the fit's objective) | 'mae', max_trees."""
    opt = opt or {}  # target 'drift': the last value plus h times the mean step over the last K lags
    max_trees = opt.get("max_trees", max_trees)
    x = f"g_{groups[0]}"
    for g in groups[1:]:
        x = f"list_concat({x}, g_{g})"
    nb = min(H, 8)
    target = opt.get("target", "level")
    obj_name = opt.get("objective", "auto")
    if obj_name == "auto":
        objd = objective(info) if target == "level" else {"objective": "Regression"}
    else:
        objd = {"objective": {"l2": "Regression", "l1": "RegressionL1", "huber": "Huber"}[obj_name]}
    params = json.dumps({**PARAMS, **opt.get("params", {}), **objd})[1:-1]
    t0 = time.time()
    n_inner, n_cal = con.execute("SELECT count(*) FILTER (WHERE is_inner), count(*) FILTER (WHERE is_cal) FROM trx").fetchone()
    if n_cal < 20:
        raise ValueError(f"too few rows for the calibration ({n_cal})")
    obj = objd["objective"]
    hd = opt.get("params", {}).get("huber_delta", 0.9)
    if opt.get("crit") == "mae" or obj == "RegressionL1":
        loss = "abs(stages[k] - ytarget)"
    elif obj == "Huber":
        loss = f"CASE WHEN abs(stages[k] - ytarget) <= {hd} THEN 0.5 * (stages[k] - ytarget) ^ 2 ELSE {hd} * (abs(stages[k] - ytarget) - {0.5 * hd}) END"
    elif obj == "Regression":
        loss = "(stages[k] - ytarget) ^ 2"
    else:  # Tweedie deviance, variance power r
        r = obj["Tweedie"]["variance_power"]
        mu = "greatest(stages[k], 1e-9)"
        loss = (f"2 * (power(ytarget, {2 - r}) / {(1 - r) * (2 - r)} - ytarget * power({mu}, {1 - r}) / {1 - r}"
                f" + power({mu}, {2 - r}) / {2 - r})")
    fmt = dict(x=x, params=params, H=H, nb=nb, loss=loss, band="d" if BAND == "d" else "1.0",
               weight="s" if WEIGHT == "s" else "1.0", tb={"level": "0", "snaive": "b_sn", "last": "b_last", "drift": "b_drift"}[target])
    con.execute(_sql("train.sql", None).split("CREATE OR REPLACE TEMP TABLE m_val")[0].format(**fmt))
    if n_inner >= 50:
        for n_val in (FIRST_TREES, max_trees):
            con.execute(_sql("train.sql", "inner").format(n_val=n_val, inner="is_inner", **fmt))
            best = con.execute("SELECT getvariable('best')").fetchone()[0]
            if best <= n_val - 100:
                break
    else:
        # Documented fallback (series too short for an inner validation): 100 trees, and the
        # band from the in-sample residuals of a model on every training row (too narrow).
        con.execute(_sql("train.sql", "inner").format(n_val=FALLBACK_TREES, inner="true", **fmt))
        con.execute(f"SET VARIABLE best = {FALLBACK_TREES}")
        best = FALLBACK_TREES
    con.execute(_sql("train.sql", "final").format(**fmt))
    qt = {int(b): np.array(q) for b, q in con.execute("SELECT b, q FROM qt").fetchall()}
    qf = con.execute("SELECT uid, h, s, d, pred FROM qf").df()
    if opt.get("qobj"):  # v3: direct quantile models for 0.1 and 0.9 (the median is the main fit)
        for name, a in (("lo", 0.1), ("hi", 0.9)):
            pq = json.dumps({**PARAMS, **opt.get("params", {}), "objective": {"Quantile": {"alpha": a}}})[1:-1]
            con.execute(f"""CREATE OR REPLACE TEMP TABLE mq AS SELECT ml_fit_agg('LgbmRegressor', ytarget, x,
                '{{{pq}, "n_estimators": {int(best)}}}', {fmt['weight']}) model FROM tr""")
            v = con.execute("SELECT fx.uid, fx.h, fx.base + ml_predict(mq.model, fx.x) q FROM fx, mq").df()
            qf = qf.merge(v.rename(columns={"q": name}), on=["uid", "h"])
    return {"qf": qf, "qt": qt, "best": int(best), "nb": nb, "inner_rows": int(n_inner), "tb": fmt["tb"], "fit_s": round(time.time() - t0, 1),
            "train_rows": int(con.execute("SELECT count(*) FROM tr").fetchone()[0])}


def compose(res: dict, H: int, nonneg: bool) -> pd.DataFrame:
    """(uid, h, q0.1 .. q0.9): s * (pred + d * (residual quantile - residual median) of the h bucket):
    the median is the model's prediction, the calibration gives the widths only (a median shift
    learnt on the last H steps before the cutoff carries that period's level change into the
    forecast). Buckets without calibration rows take the nearest bucket's quantiles."""
    qf, qt, nb = res["qf"], res["qt"], res["nb"]
    have = np.array(sorted(qt))
    b = np.minimum(nb, np.ceil(nb * qf["h"].to_numpy() / H)).astype(int)
    near = have[np.abs(have[None, :] - b[:, None]).argmin(1)]
    Q = np.stack([qt[k] - qt[k][4] for k in near])
    if "lo" in qf:  # v3 direct quantiles: 0.1 / 0.5 / 0.9 from the models, the rest by normal spacing
        from statistics import NormalDist
        z = np.array([NormalDist().inv_cdf(a) for a in QUANTILES])
        med = qf["pred"].to_numpy()[:, None]
        lo = np.minimum(qf["lo"].to_numpy()[:, None], med)
        hi = np.maximum(qf["hi"].to_numpy()[:, None], med)
        q = qf["s"].to_numpy()[:, None] * np.where(z < 0, med + z / z[0] * (lo - med), med + z / z[-1] * (hi - med))
        if nonneg:
            q = np.maximum(q, 0)
        out = qf[["uid", "h"]].copy()
        for j, a in enumerate(QUANTILES):
            out[str(a)] = q[:, j]
        return out
    unit = qf["d"].to_numpy()[:, None] if BAND == "d" else 1.0
    q = qf["s"].to_numpy()[:, None] * (qf["pred"].to_numpy()[:, None] + unit * Q)
    q = np.sort(q, axis=1)
    if nonneg:
        q = np.maximum(q, 0)
    out = qf[["uid", "h"]].copy()
    for j, a in enumerate(QUANTILES):
        out[str(a)] = q[:, j]
    return out


def cube(out: pd.DataFrame, uids: list[str], H: int) -> np.ndarray:
    """(len(uids), 9, H) in the order of uids; missing rows NaN."""
    idx = {u: i for i, u in enumerate(uids)}
    arr = np.full((len(uids), len(QUANTILES), H), np.nan)
    i = out["uid"].map(idx).to_numpy()
    ok = ~pd.isna(i)
    i, h = i[ok].astype(int), out["h"].to_numpy()[ok] - 1
    for j, a in enumerate(QUANTILES):
        arr[i, j, h] = out[str(a)].to_numpy()[ok]
    return arr


def features_fc(con, fc: pd.DataFrame, p: int, H: int, ncov: int, groups: list[str]) -> None:
    """Rebuild fcx alone (mode 'fc') for another batch of forecast windows, the model kept: the
    same features.sql as build() (large test splits are forecast in batches)."""
    _panel(con, fc, ncov)
    con.execute(_sql("features.sql").format(mode="fc", out="fcx", po=1_000_000, pc=1_000_000, ph=1_000_000,
                                            **{**_fmt(p, H, ncov, groups), "phase": _PHASE.format(ts="yt.ts")}))


def predict(con, groups: list[str], res: dict) -> dict:
    """The fitted model (table m) on the current fcx: res with a new qf (compose() as before)."""
    x = f"g_{groups[0]}"
    for g in groups[1:]:
        x = f"list_concat({x}, g_{g})"
    pre = _sql("train.sql", None).split("CREATE OR REPLACE TEMP TABLE m_val")[0]
    fx = [s for s in pre.split(";") if "TABLE fx" in s][0]
    con.execute(fx.format(x=x, tb=res.get("tb", "0")))
    qf = con.execute("SELECT fx.uid, fx.h, fx.s, fx.d, fx.base + ml_predict(m.model, fx.x) pred FROM fx, m").df()
    return {**res, "qf": qf}
