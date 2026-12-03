"""The FETS model (common/bartss.py: BART on calendar features + the state
space on its residuals) on GIFT-Eval, credentia command line only.

Validation (choices made here, per configuration, by CRPS on the validation
windows, as FETS chose per series and context):
  bart       off | on (calendar features; not for yearly / quarterly data)
  transform  none | log (only if every context is non-negative)
  kappa      width factor of the intervals, 0.2 .. 2.0
Test: the choices of a validation run (--choices), forecast once.

  run_bss.py --split validation --name bss01 --sample 30
  run_bss.py --split test --name final --choices runs/bss01/choices.json

BART is fitted once per series on at most --train-rows rows before the
split's first window cutoff of that series: no window's future is seen.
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
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
import bartss  # noqa: E402
import credentia_cli  # noqa: E402
import gift  # noqa: E402
from run import period_of  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
KAPPAS = [round(0.2 + 0.1 * i, 1) for i in range(19)]  # 0.2 .. 2.0
SUB_DAILY = ("S", "T", "H")


def base_freq(freq: str) -> str:
    f = freq.split("-")[0].lstrip("0123456789")
    return {"min": "T", "h": "H", "s": "S", "Y": "A", "YE": "A", "QE": "Q", "ME": "M"}.get(f, f)


def windows(cfg: gift.Config, max_context: int):
    """Per selected window: item_id, cutoff index in its series, context (capped)."""
    out = []
    for inp, _ in cfg.pairs:
        e = cfg.series[inp["item_id"]]
        c = (inp["start"] - e["start"]).n + inp["target"].shape[-1]
        y = np.asarray(inp["target"], dtype=float)[-max_context:]
        out.append((inp["item_id"], c, y))
    return out


def bart_means(cfg: gift.Config, wins, a, work: Path) -> dict:
    """BART mean and sd per item over the rows its windows need."""
    per = {}
    for item, c, y in wins:
        lo, hi, first = per.get(item, (10**12, 0, 10**12))
        per[item] = (min(lo, c - len(y)), max(hi, c + cfg.h), min(first, c))
    jobs, keys = [], []
    for item, (lo, hi, first) in per.items():
        e = cfg.series[item]
        y = np.asarray(e["target"], dtype=float)
        n = max(hi, len(y))
        ts = pd.period_range(e["start"], periods=n, freq=e["start"].freq).to_timestamp()
        X = bartss.calendar(ts, cfg.freq)
        yy = np.full(n, np.nan)
        yy[: len(y)] = y
        jobs.append((yy, X, first, slice(lo, hi)))
        keys.append((item, lo))
    res = bartss.bart_panel(jobs, work / "bart", n_jobs=a.jobs, train_rows=a.train_rows)
    return {item: (lo, r) for (item, lo), r in zip(keys, res)}


def run_config(name, term, key, a, choice=None) -> tuple[dict, dict]:
    cfg = gift.Config(name, term, a.split).select(a.sample)
    cfg.series = {e["item_id"]: e for e in cfg.ds.gluonts_dataset}
    work = HERE / "work" / a.name / key.replace("/", "_")
    wins = windows(cfg, a.max_context)
    period = period_of(cfg.freq, None)
    sub_daily = base_freq(cfg.freq) in SUB_DAILY
    cred = a.cred_subdaily if sub_daily else a.cred
    nonneg = all(np.nanmin(y) >= 0 for _, _, y in wins if np.isfinite(y).any())
    barts = [False, True] if base_freq(cfg.freq) not in ("A", "Q") else [False]
    transforms = ["none", "log"] if nonneg else ["none"]
    if choice is not None:
        barts, transforms = [choice["bart"]], [choice["transform"]]
    t0 = time.time()
    bm = bart_means(cfg, wins, a, work) if True in barts else {}
    t_bart = time.time() - t0
    resq, secs = {}, 0.0
    for b in barts:
        fs = []
        for item, c, y in wins:
            lo, r = bm.get(item, (0, None)) if b else (0, None)
            if r is None:
                fs.append((None, None, None))
                continue
            f, s = r
            fs.append((f[c - len(y) - lo: c - lo], f[c - lo: c - lo + cfg.h], s[c - lo: c - lo + cfg.h]))
        for tr in transforms:
            rc, offs = [], []
            for (item, c, y), (fc, _, _) in zip(wins, fs):
                r_, off = bartss.residual_contexts(y, fc, tr)
                rc.append(np.where(np.isfinite(r_), r_, np.nan))
                offs.append(off)
            extra = credentia_cli.cred_models(cred, period, work / "models", a.harmonics, a.phi)
            q, _, s_ = credentia_cli.forecast_panel(rc, cfg.h, period, work / f"ss_{b}_{tr}", models="none",
                                                    max_origins=a.max_origins, extra=extra, jobs=a.jobs)
            secs += s_
            resq[(b, tr)] = (q, offs, fs)
    caps = [bartss.cap_of(y) for _, _, y in wins]
    results = {}
    kappas = KAPPAS if choice is None else [choice["kappa"]]
    for (b, tr), (q, offs, fs) in resq.items():
        for k in kappas:
            qq = np.array([bartss.compose(q[i], fs[i][1], fs[i][2], tr, offs[i], k, nonneg, caps[i])
                           for i in range(len(wins))])
            sc = cfg.score(qq, None)
            results[(b, tr, k)] = sc
    best = min(results, key=lambda x: results[x]["CRPS"])
    sn = cfg.score(gift.seasonal_naive_quantiles(cfg))
    row = {"config": key, "windows": len(wins), "h": cfg.h, **results[best], "MASE_snaive": sn["MASE"],
           "CRPS_snaive": sn["CRPS"], "bart": best[0], "transform": best[1], "kappa": best[2],
           "seconds": round(secs + t_bart, 1), "bart_seconds": round(t_bart, 1), "period": period}
    for (b, tr), _ in resq.items():  # each structure at kappa 1 (or the chosen kappa), for the log
        k1 = 1.0 if (b, tr, 1.0) in results else kappas[0]
        row[f"CRPS_bart{int(b)}_{tr}"] = results[(b, tr, k1)]["CRPS"]
    shutil.rmtree(work, ignore_errors=True)
    return row, {"bart": best[0], "transform": best[1], "kappa": best[2]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["validation", "test"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--configs", default="all")
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--choices", default=None, help="choices.json of a validation run (test)")
    ap.add_argument("--cred", default="ar_fourier")
    ap.add_argument("--cred-subdaily", default="ar_fourier")
    ap.add_argument("--harmonics", type=int, default=6)
    ap.add_argument("--phi", type=float, default=0.95)
    ap.add_argument("--max-origins", type=int, default=1)
    ap.add_argument("--max-context", type=int, default=2000)
    ap.add_argument("--train-rows", type=int, default=8000)
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    if a.split == "test" and (a.sample or not a.choices):
        sys.exit("the test run uses every window and a validation run's --choices")
    out = HERE / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps({**vars(a), "credentia": credentia_cli.version()}, indent=1))
    chosen = json.loads(Path(a.choices).read_text()) if a.choices else None
    cpath = out / "choices.json"
    choices = json.loads(cpath.read_text()) if cpath.exists() else {}
    todo = gift.configs() if a.configs == "all" else [c for c in gift.configs() if c[2] in a.configs.split(",")]
    done = set(pl.read_csv(out / "scores.csv")["config"]) if (out / "scores.csv").exists() else set()
    t0 = time.time()
    for name, term, key in todo:
        if key in done:
            continue
        row, ch = run_config(name, term, key, a, chosen[key] if chosen else None)
        print(json.dumps(row), file=sys.stderr, flush=True)
        choices[key] = ch
        cpath.write_text(json.dumps(choices, indent=1))
        df = pl.DataFrame([row])
        if (out / "scores.csv").exists():
            df = pl.concat([pl.read_csv(out / "scores.csv"), df], how="diagonal_relaxed")
        df.write_csv(out / "scores.csv")
    print(f"{a.name}: {len(todo)} configurations in {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
