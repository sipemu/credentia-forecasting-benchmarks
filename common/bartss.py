"""The FETS model on other benchmarks, credentia command line only:

1. BART (`credentia fit "yt ~ 1 + bart(..)"`) maps calendar features (and
   known covariates, where a task has them) to the standardized target; fitted
   once per series on at most `train_rows` rows before the split's first
   window cutoff, so no window's future is seen; `credentia predict` gives
   its mean and spread on every row the windows need.
2. The state space (common/models/ar_fourier*.cred: level, AR(1), daily
   Fourier, weekly Fourier for sub-daily data) forecasts each window's
   residual: `credentia forecast report` on the residual contexts.
3. Forecast = BART at the horizon + the residual forecast; the residual
   quantiles are widened by BART's variance and by a width factor kappa,
   in the identity or the log scale (transform), as in FETS.
"""
from __future__ import annotations

import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

import credentia_cli

Z80 = 1.2815515655446004  # the 0.9 quantile of N(0, 1)


def calendar(ts: pd.DatetimeIndex, freq: str) -> dict[str, np.ndarray]:
    """Calendar features by frequency: time of day for sub-daily data, the
    weekday up to daily, the day of the year (season) for daily to monthly."""
    f = freq.split("-")[0].lstrip("0123456789")
    sub_daily = f in ("S", "T", "min", "H", "h", "s")
    out = {}
    if sub_daily:
        out["minute"] = (ts.hour * 60 + ts.minute).to_numpy(dtype=float)
    if sub_daily or f in ("D", "B"):
        out["weekday"] = ts.weekday.to_numpy(dtype=float)
    if f not in ("A", "Y", "YE", "Q", "QE"):
        out["doy"] = ts.dayofyear.to_numpy(dtype=float)
    return out


def bart_series(y: np.ndarray, X: dict[str, np.ndarray], cutoff: int, pred: slice, work: Path,
                train_rows: int = 8000, draws: int = 50) -> tuple[np.ndarray, np.ndarray] | None:
    """BART mean and sd of y on the rows `pred`, fitted on the rows before
    `cutoff` (at most train_rows of them, the observed ones). None if fewer
    than 50 observed training rows or a constant target."""
    if not X:  # no calendar feature (quarterly, yearly) and no covariate: nothing to learn
        return None
    lo = max(0, cutoff - train_rows)
    tr = np.arange(lo, cutoff)
    tr = tr[np.isfinite(y[tr])]
    for v in X.values():
        tr = tr[np.isfinite(v[tr])]
    if len(tr) < 50:
        return None
    m, sd = float(np.mean(y[tr])), float(np.std(y[tr]))
    if not sd > 0:
        return None
    work.mkdir(parents=True, exist_ok=True)
    names = list(X)
    pl.DataFrame({"yt": (y[tr] - m) / sd, **{k: X[k][tr] for k in names}}).write_parquet(work / "train.parquet")
    formula = f"yt ~ 1 + bart({', '.join(names)}, trees = 100)"
    env = {"CREDENTIA_THREADS": "1"}
    run = lambda cmd: subprocess.run(cmd, capture_output=True, text=True, env={**__import__("os").environ, **env})
    r = run([credentia_cli.CREDENTIA, "fit", formula, "--data", str(work / "train.parquet"), "--gibbs", "100",
             "--warmup", "100", "--chains", "1", "--seed", "1", "--save", str(work / "state.json")])
    if r.returncode != 0:
        raise RuntimeError(f"credentia fit: {r.stderr[-1500:]}")
    rows = np.arange(pred.start, pred.stop)
    feats = {k: np.nan_to_num(X[k][rows], nan=float(np.nanmean(X[k][tr]))) for k in names}
    pl.DataFrame(feats).write_parquet(work / "rows.parquet")
    r = run([credentia_cli.CREDENTIA, "predict", "--state", str(work / "state.json"), "--data",
             str(work / "rows.parquet"), "--draws", str(draws), "--seed", "1", "--expected",
             "--out", str(work / "draws.parquet")])
    if r.returncode != 0:
        raise RuntimeError(f"credentia predict: {r.stderr[-1500:]}")
    d = pl.read_parquet(work / "draws.parquet").sort("row", "draw")
    v = d["value"].to_numpy().reshape(-1, draws)
    shutil.rmtree(work, ignore_errors=True)  # ~3.6 MB per fit: 30k series of M5 would be 100 GB
    return m + sd * v.mean(1), sd * v.std(1)


def bart_panel(jobs: list[tuple], work: Path, n_jobs: int = 16, **kw) -> list:
    """bart_series for many series in parallel: jobs of (y, X, cutoff, pred)."""
    def one(k, job):
        return bart_series(*job, work / f"b{k}", **kw)
    with ThreadPoolExecutor(n_jobs) as pool:
        return list(pool.map(lambda kv: one(*kv), enumerate(jobs)))


def residual_contexts(ctx: np.ndarray, f: np.ndarray | None, transform: str) -> tuple[np.ndarray, float | None]:
    """The context minus BART's mean, in the identity or log scale."""
    if transform == "log":
        off = 0.1 * float(np.nanmean(np.abs(ctx))) if np.isfinite(ctx).any() else 1.0
        off = off if off > 0 else 1.0
        x = np.log(np.maximum(ctx, 0.0) + off)
        fx = np.log(np.maximum(f, 0.0) + off) if f is not None else 0.0
        return x - fx, off
    return ctx - (f if f is not None else 0.0), None


def compose(rq: np.ndarray, fh: np.ndarray | None, sh: np.ndarray | None, transform: str, off: float | None,
            kappa: float, nonneg: bool, cap: float | None = None) -> np.ndarray:
    """Quantiles (9, h) of y from the residual quantiles rq (9, h), BART's mean
    fh and sd sh at the horizon (or None), the transform and the width factor;
    clipped to +-cap (10 x the context's largest |y|) against an exploding
    back-transform."""
    med = rq[4]
    rsd = np.maximum((rq[8] - rq[0]) / (2 * Z80), 1e-12)
    if fh is None:
        base, extra = 0.0, 0.0
    elif transform == "log":
        base, extra = np.log(np.maximum(fh, 0.0) + off), sh / (np.maximum(fh, 0.0) + off)
    else:
        base, extra = fh, sh
    widen = kappa * np.sqrt(1.0 + (extra / rsd) ** 2)
    x = base + med + (rq - med) * widen
    y = np.exp(np.minimum(x, 700.0)) - off if transform == "log" else x
    if transform == "log" or nonneg:
        y = np.maximum(y, 0.0)
    if cap is not None and np.isfinite(cap):
        y = np.clip(y, -cap, cap)
    return np.sort(y, axis=0)


def cap_of(ctx: np.ndarray) -> float | None:
    v = np.abs(ctx[np.isfinite(ctx)])
    return 10.0 * float(v.max()) + 1.0 if len(v) else None
