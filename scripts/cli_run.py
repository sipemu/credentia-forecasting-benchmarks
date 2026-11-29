#!/usr/bin/env python
"""Frozen model v7 run only through the `credentia` command-line tool.

The same model as `scripts/final_run_v7.sh` (fets-credentia/src/main.rs with
FETS_MODEL=ar FETS_TRANSFORMS=none,log FETS_BART=1 FETS_CALIBRATE=1
FETS_PHI=0.9,0.95,0.98,0.995 FETS_HETERO=select FETS_WXINTERP=1
FETS_TRAINMODE=1 FETS_RETRAIN=1), with every model fit done by the CLI:

  BART          credentia fit "yt ~ 1 + bart(minute, weekday, holiday, w0.., trees = 100)"
                    --data train.parquet --gibbs 100 --warmup 100 --chains 1 --save state.json
                credentia predict --state state.json --data rows.parquet
                    --draws 100 --seed 1 --expected --out draws.parquet
  variances     credentia run cli/v7_learn[_weekly].cred --data z.parquet --iterations 150
                    --tolerance 1e-4 --format json  (closed-form VMP of the Gamma
                    precisions; `converged` and `iterations` from its JSON)
  forecast      credentia run cli/v7_known[_weekly].cred --data z.parquet --param tau_..=..
                    --predictions pred.parquet  (Kalman smoother; the NULL rows are the
                    horizon, their predictions the forecast mean and variance)

The driver (this file) does the data handling that main.rs does around the
library: windows, standardization and transforms, BART draws to z units,
the per-(series, ctx) validation choice of transform, phi, hetero and kappa
by pinball loss, quantiles and clipping.

The forecast mean and variance of the horizon are the CLI's (`run
--predictions`: posterior predictives of the missing rows with the state's
variance, credentia #1078), the convergence flag of the variance learning
is the CLI's (`converged`, #1080), and every `run` reads Parquet (#1079); a
credentia older than 9740cd24 (0.15.0 release) gives wrong variances.

One quantity the CLI still does not give comes from a numpy Kalman filter of
the same state space at the CLI-learned variances: the one-step-ahead
predictive (innovations) of every context row, for the time-of-day spread
(hetero). `run` prints the smoother's posteriors, not the filter's one-step
predictives, and `run --stream` would need the whole state space rewritten
as an `@autoupdates` stream. The filter runs only where hetero is needed (all
validation fits, the evaluation windows with hetero chosen); there the CLI's
horizon mean and variance are checked against the filter's.

Binary: env CREDENTIA, default cli/bin/credentia (a release build of
credentia-cli from sipemu/credentia main, 9740cd24 or later).

Usage:
  .venv/bin/python scripts/cli_run.py --series DE_Power_Solar \
      --shifts 8100,7400,6700,6000 --ctx 672,2000,8000 --h 96,192,288 \
      --out forecasts/cli_v7_solar_dev.parquet [--jobs 8] [--work cli/work]
Output: .parquet or .csv by extension, the schema of forecasts/final_v7.csv.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import NormalDist

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
CLI_DIR = ROOT / "cli"
CREDENTIA = os.environ.get("CREDENTIA", str(CLI_DIR / "bin" / "credentia"))
# The driver runs --jobs CLI calls at once: one thread each unless set
# (credentia >= 0.16 runs on every core by default; same results either way).
os.environ.setdefault("CREDENTIA_THREADS", "1")

QUANTILES = (0.1, 0.5, 0.9)
NQ = [NormalDist().inv_cdf(p) for p in QUANTILES]
VALIDATION = 3
PHI_LEARN = 0.98
TRAIN_ROWS = 35_040
TRANSFORMS = ("None", "Log")
PHIS = (0.9, 0.95, 0.98, 0.995)
HETEROS = (False, True)
KAPPAS = [i / 10 for i in range(5, 16)]
# Gamma priors of the precisions: shape 2, rate 2 * typical variance (in the .cred files).


def ssum(x: np.ndarray) -> float:
    """Sequential sum (Rust's iter().sum()), not numpy's pairwise sum."""
    return float(np.cumsum(x)[-1]) if len(x) else 0.0


def mean_sd(x: np.ndarray) -> tuple[float, float]:
    n = len(x)
    m = ssum(x) / n
    d = x - m
    return m, math.sqrt(ssum(d * d) / n)


def sh(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, cmd))}\n{r.stderr[-2000:]}")
    return r


# ---------------------------------------------------------------- data


class Series:
    def __init__(self, export: Path, sid: str):
        self.id = sid
        d = pl.read_csv(export / f"{sid}.csv")
        self.y = d[:, 0].to_numpy().astype(float)
        self.minute = d["minute"].to_numpy().astype(float)
        self.weekday = d["weekday"].to_numpy().astype(float)
        self.holiday = d["holiday"].to_numpy().astype(float)
        self.epoch = d["epoch_min"].to_numpy().astype(np.int64)
        self.n = len(self.y)
        self.weather = None
        self.nwp: dict[tuple[int, int], np.ndarray] = {}
        wpath = export / f"{sid}.weather.csv"
        if wpath.exists():
            w = pl.read_csv(wpath, infer_schema_length=0).with_columns(pl.all().cast(pl.Float64))
            header = w.columns
            self.weather = self._derive(header, w.to_numpy())
            assert len(self.weather) == self.n
            npath = export / f"{sid}.nwp.csv"
            if npath.exists():
                nw = pl.read_csv(npath, infer_schema_length=0).with_columns(pl.all().cast(pl.Float64))
                assert nw.columns[3:] == header, "nwp columns"
                arr = nw.to_numpy()
                keys = arr[:, :2].astype(int)
                for (shf, hh) in {tuple(k) for k in keys}:
                    sel = (keys[:, 0] == shf) & (keys[:, 1] == hh)
                    rows = arr[sel]
                    rows = rows[np.argsort(rows[:, 2], kind="stable")]
                    self.nwp[(shf, hh)] = self._derive(header, rows[:, 3:])
        ws = export / f"{sid}.wxstart"
        self.wxstart = int(ws.read_text().strip() or 0) if ws.exists() else 0

    @staticmethod
    def _derive(header, rows):
        """Own wind columns ws_*: square and cube capped at 15 m/s appended (main.rs derive)."""
        extra = []
        for j, name in enumerate(header):
            if name.startswith("ws_"):
                v = rows[:, j]
                extra += [v * v, np.minimum(v, 15.0) ** 3]
        return np.column_stack([rows] + extra) if extra else rows

    def spd(self, start: int, n: int) -> int:
        d = np.diff(self.epoch[start:start + n])
        d = np.sort(d[d > 0])
        step = int(d[len(d) // 2]) if len(d) else 15
        return max(1440 // max(step, 1), 1)

    def raw_weather(self, start: int, ctx: int, h: int, shift: int | None) -> np.ndarray | None:
        """Raw weather of ctx + h rows: the horizon from the ECMWF run of an
        evaluation shift when there is one; interpolated linearly between full
        hours within these rows (FETS_WXINTERP=1) for series with NWP runs."""
        if self.weather is None:
            return None
        w = self.weather[start:start + ctx + h].copy()
        f = self.nwp.get((shift, h)) if shift is not None else None
        if f is not None:
            w[ctx:] = f
        if self.nwp:
            anchors = np.nonzero((self.minute[start:start + ctx + h].astype(np.int64) % 60) == 0)[0]
            if len(anchors) >= 2:
                orig = w.copy()
                for a, b in zip(anchors[:-1], anchors[1:]):
                    if b - a > 1:
                        i = np.arange(a + 1, b)
                        fr = ((i - a) / (b - a))[:, None]
                        w[a + 1:b] = orig[a] + fr * (orig[b] - orig[a])
        return w

    def features(self, start: int, ctx: int, h: int, shift: int | None) -> tuple[dict, list[str]]:
        n = ctx + h
        cols = {
            "minute": self.minute[start:start + n],
            "weekday": self.weekday[start:start + n],
            "holiday": self.holiday[start:start + n],
        }
        names = ["minute", "weekday", "holiday"]
        w = self.raw_weather(start, ctx, h, shift)
        if w is not None:
            for j in range(w.shape[1]):
                cols[f"w{j}"] = w[:, j]
                names.append(f"w{j}")
        return cols, names


# ---------------------------------------------------------------- BART (CLI)


class Bart:
    """A BART of the standardized target trained by `credentia fit`."""

    def __init__(self, s: Series, cutoff: int, work: Path, tag: str):
        start = max(cutoff - TRAIN_ROWS, 0, s.wxstart)
        if cutoff < start + 2000:
            raise RuntimeError(f"{s.id}: too little history to train BART at {cutoff} (v7's window BART is not ported)")
        y = s.y[start:cutoff]
        self.mean, sd = mean_sd(y)
        self.sd = max(sd, 1e-9)
        cols, names = s.features(start, cutoff - start, 0, None)
        cols["yt"] = (y - self.mean) / self.sd
        self.dir = (work / f"bart_{tag}").resolve()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state = self.dir / "state.json"
        self.formula = f"yt ~ 1 + bart({', '.join(names)}, trees = 100)"
        self.rows = cutoff - start
        if not self.state.exists():
            data = self.dir / "train.parquet"
            pl.DataFrame(cols).write_parquet(data)
            sh([CREDENTIA, "fit", self.formula, "--data", str(data), "--gibbs", "100", "--warmup", "100",
                "--chains", "1", "--save", str(self.state)])

    def predict(self, s: Series, windows: list[tuple[int, int, int, int | None]]) -> dict:
        """Draws' mean and sd of y on each window's rows (start, ctx, h, shift),
        one CLI call for all of them (each row's draws are its own)."""
        frames, keys = [], []
        for (start, ctx, h, shift) in windows:
            cols, _ = s.features(start, ctx, h, shift)
            frames.append(pl.DataFrame(cols))
            keys.append((start, ctx, h, shift))
        name = f"pred_{abs(hash(tuple(keys))) % 10**12}"
        out = self.dir / f"{name}.draws.parquet"
        if not out.exists():
            data = self.dir / f"{name}.parquet"
            pl.concat(frames).write_parquet(data)
            sh([CREDENTIA, "predict", "--state", str(self.state), "--data", str(data), "--draws", "100",
                "--seed", "1", "--expected", "--out", str(out)])
        d = pl.read_parquet(out).sort(["row", "draw"])
        vals = d["value"].to_numpy().reshape(-1, 100)
        m = np.cumsum(vals, axis=1)[:, -1] / 100
        dev = vals - m[:, None]
        v = np.cumsum(dev * dev, axis=1)[:, -1] / 100
        f = self.mean + self.sd * m
        sf = self.sd * np.sqrt(v)
        res, off = {}, 0
        for k in keys:
            n = k[1] + k[2]
            res[k] = (f[off:off + n], sf[off:off + n])
            off += n
        return res


# ---------------------------------------------------------------- state space (CLI)


def model_file(kind: str, weekly: bool) -> Path:
    return CLI_DIR / f"v7_{kind}{'_weekly' if weekly else ''}.cred"


def write_y(path: Path, z: np.ndarray, h: int):
    """The context z and h missing (NULL) rows as a one-column Parquet table."""
    y = [float(v) for v in z] + [None] * h
    pl.DataFrame({"y": y}, schema={"y": pl.Float64}).write_parquet(path)


def learn_cli(z: np.ndarray, spd: int, weekly: bool, path: Path) -> tuple[dict, int, bool | None]:
    """VMP of the Gamma precisions (at most 150 iterations, tolerance 1e-4 on
    the free energy, as main.rs) -> variances 1/E[tau], iterations, converged."""
    out = path.with_suffix(".post.json")
    if not out.exists():
        write_y(path, z, 0)
        r = sh([CREDENTIA, "run", str(model_file("learn", weekly)), "--data", str(path), "--iterations", "150",
                "--tolerance", "1e-4",
                "--param", f"phi={PHI_LEARN}", "--param", f"spd={spd}", "--param", f"harmonics={min(spd // 2, 10)}",
                *(["--param", f"week={7 * spd}"] if weekly else []), "--format", "json"])
        j = json.loads(r.stdout)
        post = {k: v["mean"] for k, v in j["posteriors"].items() if k.startswith("tau_")}
        out.write_text(json.dumps({"tau": post, "iterations": j["iterations"], "converged": j["converged"]}))
        path.unlink(missing_ok=True)
    j = json.loads(out.read_text())
    var = {k[4:]: 1.0 / m for k, m in j["tau"].items()}
    return var, int(j["iterations"]), j["converged"]


def kalman_cli(z: np.ndarray, h: int, spd: int, weekly: bool, phi: float, var: dict, path: Path):
    """Kalman smoother at known precisions; the forecast mean and variance of
    the h missing rows (posterior predictives)."""
    pred = path.with_suffix(".pred.parquet")
    if not pred.exists():
        write_y(path, z, h)
        params = [f"phi={phi}", f"spd={spd}", f"harmonics={min(spd // 2, 10)}"]
        if weekly:
            params.append(f"week={7 * spd}")
        params += [f"tau_{k}={1.0 / v!r}" for k, v in var.items()]
        # The posteriors on stdout are not needed: only the predictions file.
        _run_devnull([CREDENTIA, "run", str(model_file("known", weekly)), "--data", str(path), "--format", "csv",
                      "--predictions", str(pred), *sum((["--param", p] for p in params), [])])
        path.unlink(missing_ok=True)
    d = pl.read_parquet(pred)
    if "converged" in d.columns and d["converged"].null_count() < d.height:
        assert bool(d["converged"].all()), f"{pred}: Kalman smoother not converged"
    idx = d["variable"].str.extract(r"\[(\d+)\]").cast(pl.Int64).to_numpy()
    order = np.argsort(idx)
    return d["mean"].to_numpy()[order], d["variance"].to_numpy()[order]


def _run_devnull(cmd):
    r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}\n{r.stderr[-2000:]}")


def kalman_predictive(z: np.ndarray, h: int, spd: int, weekly: bool, phi: float, var: dict):
    """The Kalman filter of the same state space as the .cred files: the
    one-step-ahead predictive mean/variance of every context row (the CLI
    does not output these; only hetero needs them) and the multi-step
    forecast of the h horizon rows (only to check the CLI's)."""
    blocks = [(np.array([[1.0]]), np.array([1.0]), var["level"]), (np.array([[phi]]), np.array([1.0]), var["ar"])]

    def fourier(period, k, v):
        d = 2 * k
        F = np.zeros((d, d))
        hv = np.zeros(d)
        for j in range(1, k + 1):
            lam = 2 * math.pi * j / period
            s_, c_ = math.sin(lam), math.cos(lam)
            i = 2 * (j - 1)
            F[i, i], F[i, i + 1], F[i + 1, i], F[i + 1, i + 1] = c_, s_, -s_, c_
            hv[i] = 1.0
        return F, hv, v

    blocks.append(fourier(float(spd), min(spd // 2, 10), var["daily"]))
    if weekly:
        blocks.append(fourier(float(7 * spd), 4, var["weekly"]))
    d = sum(len(b[1]) for b in blocks)
    F = np.zeros((d, d))
    H = np.zeros(d)
    q = np.zeros(d)
    o = 0
    for (Fb, hb, v) in blocks:
        k = len(hb)
        F[o:o + k, o:o + k] = Fb
        H[o:o + k] = hb
        q[o:o + k] = v
        o += k
    Q = np.diag(q)
    r = var["obs"]
    m = np.zeros(d)
    P = np.eye(d)
    zz = np.concatenate([z, np.full(h, np.nan)])
    mean = np.empty(len(zz))
    vv = np.empty(len(zz))
    for t, zt in enumerate(zz):
        a = F @ m
        P = F @ P @ F.T + Q
        ph = P @ H
        S = H @ ph + r
        mean[t], vv[t] = H @ a, S
        if t >= len(z):
            m = a
            continue
        K = ph / S
        m = a + K * (zt - mean[t])
        P = P - np.outer(K, ph)
        P = 0.5 * (P + P.T)
    return mean, vv


MAX_GAP = {"mean": 0.0, "var": 0.0}


def check_cli(cli_mean, cli_var, filter_mean, filter_var):
    """The CLI's forecast and the driver's filter must agree (same model)."""
    gm = float(np.max(np.abs(cli_mean - filter_mean)))
    gv = float(np.max(np.abs(cli_var - filter_var) / filter_var))
    MAX_GAP["mean"] = max(MAX_GAP["mean"], gm)
    MAX_GAP["var"] = max(MAX_GAP["var"], gv)
    if gm > 1e-6 or gv > 1e-6:
        raise RuntimeError(f"CLI forecast and driver filter differ: mean by {gm}, variance by {gv} (relative)")


def hetero_mult(s: Series, start: int, ctx: int, h: int, z: np.ndarray, pm: np.ndarray, pv: np.ndarray, spd: int):
    slot = lambda t: np.minimum((s.minute[t].astype(np.int64) * spd) // 1440, spd - 1)
    ts = np.arange(min(ctx, 96), ctx)
    e = (z[ts] - pm[ts]) / np.sqrt(np.maximum(pv[ts], 1e-12))
    sl = slot(start + ts)
    ss2 = np.zeros(spd)
    cnt = np.zeros(spd)
    for k_, ee in zip(sl, e):  # sequential, as main.rs
        ss2[k_] += ee * ee
        cnt[k_] += 1.0
    raw = np.where(cnt > 0, ss2 / np.where(cnt > 0, cnt, 1), 1.0)
    mult = np.array([math.sqrt(sum(raw[(k + spd + dd - 2) % spd] for dd in range(5)) / 5.0) for k in range(spd)])
    mult = np.clip(mult, 0.2, 3.0)
    return mult[slot(start + ctx + np.arange(h))]


# ---------------------------------------------------------------- windows


class Window:
    """A window's transformed, standardized context z (minus BART's mean)."""

    def __init__(self, s: Series, start: int, ctx: int, h: int, transform: str, bart_fs):
        raw = s.y[start:start + ctx]
        self.start, self.ctx, self.h, self.transform = start, ctx, h, transform
        self.offset = 0.1 * (ssum(raw) / len(raw)) if transform == "Log" else None
        x = np.log(raw + self.offset) if self.offset is not None else raw.copy()
        self.mu, sd = mean_sd(x)
        self.sd = max(sd, 1e-9)
        f, sf = bart_fs
        if self.offset is not None:
            fp = np.maximum(f, 0.0) + self.offset
            bx, bsx = np.log(fp), sf / fp
        else:
            bx, bsx = f, sf
        self.bmean = (bx - self.mu) / self.sd
        self.bsd = bsx / self.sd
        self.z = (x - self.mu) / self.sd - self.bmean[:ctx]
        self.nonneg = bool(np.all(raw >= 0))
        self.spd = s.spd(start, ctx)
        self.weekly = ctx >= 2 * 7 * self.spd

    def back(self, m: np.ndarray, sdz: np.ndarray):
        """Quantiles (3, h) and the predictive mean of y from z ~ N(m, sdz²)."""
        clip = (lambda v: np.maximum(v, 0.0)) if self.nonneg else (lambda v: v)
        qs = []
        for e in NQ:
            x = self.mu + self.sd * (m + e * sdz)
            qs.append(clip(np.maximum(np.exp(x) - self.offset, 0.0) if self.offset is not None else x))
        mx, sx = self.mu + self.sd * m, self.sd * sdz
        pt = np.maximum(np.exp(mx + 0.5 * sx * sx) - self.offset, 0.0) if self.offset is not None else mx
        return np.array(qs), clip(pt)


def pinball(y: np.ndarray, q: np.ndarray) -> float:
    tot = 0.0
    for p, qv in zip(QUANTILES, q):
        tot += float(np.sum(np.where(y >= qv, 2 * p * (y - qv), 2 * (1 - p) * (qv - y))))
    return tot


# ---------------------------------------------------------------- driver


def run_series(s: Series, ctxs, hs, shifts, work: Path, pool: ThreadPoolExecutor, log):
    t0 = time.time()
    work.mkdir(parents=True, exist_ok=True)
    max_s, max_h, max_c = max(shifts), max(hs), max(ctxs)
    # BART: once before the earliest validation context, and per shift (FETS_RETRAIN).
    cut0 = s.n - (max_s + (VALIDATION + 1) * max_h + max_c)
    futs = {"init": pool.submit(Bart, s, cut0, work, f"init_{cut0}")}
    for sh_ in shifts:
        c = s.n - sh_ - max_h
        futs[sh_] = pool.submit(Bart, s, c, work, f"shift{sh_}_{c}")
    barts = {k: f.result() for k, f in futs.items()}
    log(f"{s.id}: {len(barts)} BART fits [{time.time() - t0:.0f}s]")

    # Learning + validation windows (shift None), evaluation windows (shift).
    end = s.n - max_s - max_h
    learn_end = end - VALIDATION * max_h
    lw, ew = [], []
    for c_req in ctxs:
        c = min(c_req, learn_end)
        lw.append((learn_end - c, c, 0, None))
        for k in range(VALIDATION):
            o = learn_end + k * max_h
            cc = min(c_req, o)
            lw.append((o - cc, cc, max_h, None))
    for c_req in ctxs:
        for h in hs:
            for sh_ in shifts:
                ln = s.n - sh_
                c = min(c_req, ln - h)
                ew.append((sh_, (ln - h - c, c, h, sh_)))
    pf = {"init": pool.submit(barts["init"].predict, s, sorted(set(lw)))}
    for sh_ in shifts:
        pf[sh_] = pool.submit(barts[sh_].predict, s, sorted({w for x, w in ew if x == sh_}))
    bp = {k: f.result() for k, f in pf.items()}
    log(f"{s.id}: BART predictions [{time.time() - t0:.0f}s]")

    # Phase 1: per (ctx, transform) variances, then validation of phi, hetero, kappa.
    def learn_group(c_req, tr):
        c = min(c_req, learn_end)
        raw = s.y[learn_end - c:learn_end]
        if tr == "Log" and not (np.all(raw >= 0) and np.any(raw > 0)):
            return None
        w = Window(s, learn_end - c, c, 0, tr, bp["init"][(learn_end - c, c, 0, None)])
        return learn_cli(w.z, w.spd, w.weekly, work / f"learn_c{c_req}_{tr}.parquet")

    lf = {(c, tr): pool.submit(learn_group, c, tr) for c in ctxs for tr in TRANSFORMS}
    learned, fitinfo = {}, {}
    for k, f in lf.items():
        r = f.result()
        learned[k] = None if r is None else r[0]
        fitinfo[k] = None if r is None else r[1:]
    log(f"{s.id}: variances learned [{time.time() - t0:.0f}s]")

    def val_fit(c_req, tr, phi, k):
        o = learn_end + k * max_h
        cc = min(c_req, o)
        key = (o - cc, cc, max_h, None)
        w = Window(s, o - cc, cc, max_h, tr, bp["init"][key])
        var = learned[(c_req, tr)]
        m, v = kalman_cli(w.z, max_h, w.spd, w.weekly, phi, var, work / f"val_c{c_req}_{tr}_p{phi}_k{k}.parquet")
        pm, pv = kalman_predictive(w.z, max_h, w.spd, w.weekly, phi, var)  # for hetero only
        check_cli(m, v, pm[cc:], pv[cc:])
        hm = hetero_mult(s, o - cc, cc, max_h, w.z, pm, pv, w.spd)
        return o, w, m, v, hm

    jobs = {}
    for c_req in ctxs:
        for tr in TRANSFORMS:
            if learned[(c_req, tr)] is None:
                continue
            for phi in PHIS:
                for k in range(VALIDATION):
                    jobs[(c_req, tr, phi, k)] = pool.submit(val_fit, c_req, tr, phi, k)
    vals = {k: f.result() for k, f in jobs.items()}
    choice = {}
    for c_req in ctxs:
        best = None
        for tr in TRANSFORMS:
            if learned[(c_req, tr)] is None:
                continue
            for phi in PHIS:
                for het in HETEROS:
                    fits = []
                    for k in range(VALIDATION):
                        o, w, m, v, hm = vals[(c_req, tr, phi, k)]
                        vk = v * hm * hm if het else v
                        fits.append((o, w, m + w.bmean[w.ctx:], np.sqrt(np.maximum(vk + w.bsd[w.ctx:] ** 2, 0.0))))
                    for kappa in KAPPAS:
                        loss = 0.0
                        for o, w, mz, sz in fits:
                            q, _ = w.back(mz, sz * kappa)
                            loss += pinball(s.y[o:o + max_h], q)
                        loss /= VALIDATION * max_h
                        if best is None or loss < best["val"]:
                            best = dict(transform=tr, phi=phi, hetero=het, kappa=kappa, val=loss)
        choice[c_req] = best
        log(f"{s.id} ctx={c_req}: {best} variances={learned[(c_req, best['transform'])]}")
    log(f"{s.id}: validation done [{time.time() - t0:.0f}s]")

    # Phase 2: evaluation windows at the chosen settings, BART retrained per shift.
    def eval_fit(c_req, sh_, key):
        start, c, h, _ = key
        ch = choice[c_req]
        t = time.time()
        var = learned[(c_req, ch["transform"])]
        w = Window(s, start, c, h, ch["transform"], bp[sh_][key])
        m, v = kalman_cli(w.z, h, w.spd, w.weekly, ch["phi"], var, work / f"eval_c{c_req}_h{h}_s{sh_}.parquet")
        if ch["hetero"]:
            pm, pv = kalman_predictive(w.z, h, w.spd, w.weekly, ch["phi"], var)  # one-step innovations
            check_cli(m, v, pm[c:], pv[c:])
            hm = hetero_mult(s, start, c, h, w.z, pm, pv, w.spd)
            v = v * hm * hm
        mz = m + w.bmean[c:]
        sz = ch["kappa"] * np.sqrt(np.maximum(v + w.bsd[c:] ** 2, 0.0))
        q, pt = w.back(mz, sz)
        iters, conv = fitinfo[(c_req, ch["transform"])]
        wsrc = "none" if s.weather is None else ("nwp" if (sh_, h) in s.nwp else ("own" if not s.nwp else "hist_fc"))
        return pl.DataFrame({
            "series": s.id, "context_length": c_req, "horizon": h, "shift": sh_, "step": np.arange(h),
            "y": s.y[start + c:start + c + h], "mean": pt, "sd": sz, "q0.1": q[0], "q0.5": q[1], "q0.9": q[2],
            "transform": ch["transform"], "kappa": ch["kappa"], "weather": wsrc, "iterations": iters,
            "converged": conv, "seconds": round(time.time() - t, 3), "error": None,
        }, schema_overrides={"converged": pl.Boolean, "error": pl.String})

    efs = []
    for c_req in ctxs:
        for h in hs:
            for sh_ in shifts:
                ln = s.n - sh_
                c = min(c_req, ln - h)
                efs.append(pool.submit(eval_fit, c_req, sh_, (ln - h - c, c, h, sh_)))
    out = pl.concat([f.result() for f in efs])
    log(f"{s.id}: {len(efs)} windows [{time.time() - t0:.0f}s]")
    return out, choice


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", default=str(ROOT / "export"))
    ap.add_argument("--series", required=True, help="comma-separated series ids")
    ap.add_argument("--shifts", default="5500:1001:132")
    ap.add_argument("--ctx", default="672,2000,8000")
    ap.add_argument("--h", default="96,192,288")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=str(CLI_DIR / "work"))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--keep-work", action="store_true", help="keep the work directory (fits, draws)")
    a = ap.parse_args()

    def lst(v):
        if ":" in v:
            hi, lo, st = map(int, v.split(":"))
            return list(range(hi, lo - 1, -st))
        return [int(x) for x in v.split(",")]

    shifts, ctxs, hs = lst(a.shifts), lst(a.ctx), lst(a.h)
    log = lambda m: print(m, file=sys.stderr, flush=True)
    frames, choices = [], {}
    t0 = time.time()
    with ThreadPoolExecutor(a.jobs) as pool:
        for sid in a.series.split(","):
            s = Series(Path(a.export), sid)
            df, ch = run_series(s, ctxs, hs, shifts, Path(a.work) / sid, pool, log)
            frames.append(df)
            choices[sid] = ch
    out = pl.concat(frames).sort(["series", "context_length", "horizon", "shift", "step"])
    if a.out.endswith(".parquet"):
        out.write_parquet(a.out)
    else:
        out.write_csv(a.out)
    Path(a.out).with_suffix(".choices.json").write_text(json.dumps(choices, indent=1))
    log(f"wrote {a.out}: {out.height} rows in {time.time() - t0:.0f}s "
        f"(CLI forecast vs driver filter: max |d mean| = {MAX_GAP['mean']:.2e}, "
        f"max relative |d variance| = {MAX_GAP['var']:.2e})")
    if not a.keep_work:
        shutil.rmtree(a.work, ignore_errors=True)


if __name__ == "__main__":
    main()
