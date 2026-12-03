"""credentia (command line only) on GIFT-Eval: per configuration, every
window's context is a series of one `credentia forecast report` call; its
quantiles are scored with the official metrics (gift.py).

  run.py --split validation --sample 200 --name dev01 [--models auto] ...
  run.py --split test --name final ...        (once, with the frozen settings)

Writes runs/<name>/scores.csv (one row per configuration) and
runs/<name>/settings.json; with --keep, the quantiles per configuration.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from gluonts.time_feature import get_seasonality

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
import credentia_cli  # noqa: E402
import gift  # noqa: E402

HERE = Path(__file__).resolve().parent.parent

# Seasonal period credentia is told per frequency (a model choice; the
# metrics use gluonts' seasonality as the leaderboard does).
PERIOD = {"S": 60, "T": 60, "5T": 288, "10T": 144, "15T": 96, "H": 24, "D": 7, "W": 52, "M": 12, "Q": 4, "A": 1}


def period_of(freq: str, cap: int | None) -> int:
    f = freq.split("-")[0]
    f = {"Y": "A", "YE": "A", "QE": "Q", "ME": "M", "h": "H", "min": "T"}.get(f, f)
    # Not in the table (e.g. 10S): gluonts' seasonality, the seasonal naive's period.
    p = PERIOD.get(f) or get_seasonality(freq)
    return min(p, cap) if cap else p


def forecast(cfg: gift.Config, a, work: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Quantiles (windows, 9, h) and means (windows, h) from the credentia CLI."""
    contexts = [np.where(np.isfinite(y), y, np.nan) for _, _, y in cfg.contexts(a.max_context)]
    period = period_of(cfg.freq, a.period_cap)
    extra = a.extra.split() + credentia_cli.cred_models(a.cred, period, work / "models", a.harmonics, a.phi)
    q, m, secs = credentia_cli.forecast_panel(contexts, cfg.h, period, work, models=a.models, method=a.method,
                                              max_origins=a.max_origins, extra=extra, jobs=a.jobs)
    return q, m, {"seconds": round(secs, 1), "period": period}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["validation", "test"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--configs", default="all", help="comma-separated leaderboard keys, or all")
    ap.add_argument("--sample", type=int, default=None, help="at most n windows per configuration (validation)")
    ap.add_argument("--models", default="auto")
    ap.add_argument("--method", default="stacking")
    ap.add_argument("--max-origins", type=int, default=1)
    ap.add_argument("--max-context", type=int, default=2000)
    ap.add_argument("--period-cap", type=int, default=None)
    ap.add_argument("--cred", default="", help="comma-separated models of common/models (e.g. level_fourier)")
    ap.add_argument("--harmonics", type=int, default=6)
    ap.add_argument("--phi", type=float, default=0.95, help="AR(1) coefficient of ar_fourier / level_ar")
    ap.add_argument("--extra", default="", help="more credentia forecast options")
    ap.add_argument("--jobs", type=int, default=16, help="credentia processes per configuration")
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    if a.split == "test" and a.sample:
        sys.exit("the test run uses every window")
    out = HERE / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps({**vars(a), "credentia": credentia_cli.version()}, indent=1))
    todo = gift.configs() if a.configs == "all" else [c for c in gift.configs() if c[2] in a.configs.split(",")]
    done = set(pl.read_csv(out / "scores.csv")["config"]) if (out / "scores.csv").exists() else set()
    t0 = time.time()
    for name, term, key in todo:
        if key in done:
            continue
        cfg = gift.Config(name, term, a.split).select(a.sample)
        work = HERE / "work" / a.name / key.replace("/", "_")
        q, m, info = forecast(cfg, a, work)
        sc = cfg.score(q, m)
        sn = cfg.score(gift.seasonal_naive_quantiles(cfg))  # the reference of the relative scores
        row = {"config": key, "windows": len(cfg.pairs), "h": cfg.h, **sc,
               "MASE_snaive": sn["MASE"], "CRPS_snaive": sn["CRPS"], **info}
        print(json.dumps(row), file=sys.stderr, flush=True)
        df = pl.DataFrame([row])
        if (out / "scores.csv").exists():
            df = pl.concat([pl.read_csv(out / "scores.csv"), df], how="diagonal_relaxed")
        df.write_csv(out / "scores.csv")
        if a.keep:
            np.savez_compressed(out / f"{key.replace('/', '_')}.npz", q=q, mean=m)
        shutil.rmtree(work, ignore_errors=True)
    print(f"{a.name}: {len(todo)} configurations in {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
