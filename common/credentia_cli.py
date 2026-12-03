"""Forecast a panel of contexts with the credentia command line only.

Each context (one forecast window) is one series of `credentia forecast
report`; the windows are split across `jobs` processes, because `report`
forecasts its series one after another (credentia 0.16.2 ignores
--threads there). The series are independent, so the split does not change
any forecast.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
CREDENTIA = os.environ.get("CREDENTIA", str(ROOT / "bin" / "credentia"))
QUANTILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
LEVELS = (0.2, 0.4, 0.6, 0.8)  # central intervals: lo/hi of level L are the quantiles (1 -/+ L) / 2
COLS = ("lo_80", "lo_60", "lo_40", "lo_20", "median", "hi_20", "hi_40", "hi_60", "hi_80")


def version() -> str:
    return subprocess.run([CREDENTIA, "--version"], capture_output=True, text=True).stdout.strip()


MODELS = ROOT / "common" / "models"
MIN_OBS = 3
MAX_SERIES = 250


def cred_models(names: str, period: int, work: Path, harmonics: int = 6, phi: float = 0.95) -> list[str]:
    """`--cred` options for comma-separated model names in common/models
    (level_fourier: `harmonics` capped at (period - 1) / 2, below the Nyquist
    harmonic whose sine vanishes; the level where that leaves none).
    Each model is copied into `work` with its `param` defaults set."""
    out = []
    work.mkdir(parents=True, exist_ok=True)
    shutil.copy(MODELS / "statespace.cred", work / "statespace.cred")
    for name in [n for n in names.split(",") if n]:
        if name in ("level_fourier", "ar_fourier") and (period - 1) // 2 < 1:
            name = {"level_fourier": "level", "ar_fourier": "level_ar"}[name]
        src = (MODELS / f"{name}.cred").read_text()
        src = re.sub(r"param harmonics = \d+;", f"param harmonics = {min(harmonics, (period - 1) // 2)};", src)
        src = re.sub(r"param phi = [0-9.]+;", f"param phi = {phi};", src)
        src = re.sub(r"param week = \d+;", f"param week = {7 * period};", src)
        (work / f"{name}.cred").write_text(src)
        out += ["--cred", f"{name}={work / f'{name}.cred'}"]
    return out


def forecast_panel(contexts: list[np.ndarray], h: int, period: int, work: Path, *, models: str = "auto",
                   method: str = "stacking", max_origins: int | None = 1, extra: list[str] = (),
                   jobs: int = 16) -> tuple[np.ndarray, np.ndarray, float]:
    """Quantiles (n, 9, h) at QUANTILES, means (n, h) and the wall seconds."""
    work.mkdir(parents=True, exist_ok=True)
    all_n = len(contexts)
    # A context with fewer than MIN_OBS observed values before the backtest origin
    # (the last h steps are held out by `--max-origins 1`) gets a fallback forecast
    # without credentia: the observed values' mean and normal quantiles of their spread.
    hold = h if max_origins else 0
    ok = [i for i, y in enumerate(contexts) if np.isfinite(np.asarray(y, dtype=float)[:len(y) - hold]).sum() >= MIN_OBS]
    if len(ok) < all_n:
        full_q = np.empty((all_n, len(QUANTILES), h))
        full_m = np.empty((all_n, h))
        z = np.array([-1.2815515655446004, -0.8416212335729143, -0.5244005127080407, -0.2533471031357997, 0.0,
                      0.2533471031357997, 0.5244005127080407, 0.8416212335729143, 1.2815515655446004])
        for i in set(range(all_n)) - set(ok):
            y = np.asarray(contexts[i], dtype=float)
            y = y[np.isfinite(y)]
            mu = float(y.mean()) if len(y) else 0.0
            sd = float(y.std()) if len(y) > 1 else 0.0
            full_q[i], full_m[i] = (mu + sd * z)[:, None], mu
        if ok:
            q, m, secs = forecast_panel([contexts[i] for i in ok], h, period, work, models=models, method=method,
                                        max_origins=max_origins, extra=extra, jobs=jobs)
            full_q[ok], full_m[ok] = q, m
        else:
            secs = 0.0
        return full_q, full_m, secs
    n = all_n
    # At most MAX_SERIES series per `report` call: it keeps every series' outputs in
    # memory (16 shards of M5's 30k series took ~60 GB); the calls run `jobs` at a time.
    shards = np.array_split(np.arange(n), max(min(jobs, n), -(-n // MAX_SERIES)))

    def one(k, idx):
        d = work / f"s{k}"
        d.mkdir(exist_ok=True)
        ids = np.concatenate([np.full(len(contexts[i]), i, dtype=np.int64) for i in idx])
        ys = np.concatenate([np.asarray(contexts[i], dtype=float) for i in idx])
        (pl.DataFrame({"series_id": ids, "y": ys}).with_columns(pl.col("y").fill_nan(None))
         .write_parquet(d / "actuals.parquet"))
        cmd = [CREDENTIA, "forecast", "report", "--actuals", str(d / "actuals.parquet"), "--horizon", str(h),
               "--period", str(period), "--models", models, "--method", method,
               "--levels", ",".join(map(str, LEVELS)), "--out-dir", str(d / "out"), "--format", "parquet",
               "--threads", "1", "--quiet", "--json", *extra]
        if max_origins:
            cmd += ["--max-origins", str(max_origins)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"{' '.join(cmd)}\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
        return pl.read_parquet(d / "out" / "report_forecast.parquet").filter(pl.col("kind") == "forecast")

    t = time.time()
    with ThreadPoolExecutor(min(jobs, len(shards))) as pool:
        parts = list(pool.map(lambda kv: one(*kv), enumerate(shards)))
    secs = time.time() - t
    f = pl.concat(parts).sort("series_id", "h")
    assert np.array_equal(f["series_id"].to_numpy().astype(int), np.repeat(np.arange(n), h)), "forecast rows"
    col = lambda c: f[c].to_numpy().astype(float).reshape(n, h)
    q = np.stack([col(c) for c in COLS], axis=1)
    return q, col("mean"), secs
