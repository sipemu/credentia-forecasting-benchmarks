"""Score credentia forecasts with the upstream FETS metrics and compare
against the published per-window results on the same windows.

Usage: [FETS_MODEL=name] score.py forecasts.csv [label]
"""
import json, sys
from pathlib import Path
import numpy as np, polars as pl

ROOT = Path(__file__).resolve().parents[1]
S, Q = 96, [0.1, 0.5, 0.9]
# point forecast column: "q0.5" (median) or "mean" (predictive mean)
import os
POINT = os.environ.get("FETS_POINT", "mean")
# the model name in the scores (another own model: FETS_MODEL=anofox_ml)
MODEL = os.environ.get("FETS_MODEL", "credentia")

def ql(y, p, q):  # upstream _quantile_loss, vectorized
    e = y - p
    return np.where(e >= 0, 2 * q * e, 2 * (1 - q) * (-e))

def metrics(y, qs, y_train, point):
    """NRMSE (mean_abs), MASE and nCRPS (local seasonal naive), PICP."""
    H = len(y)
    naive = np.tile(y_train[-S:], int(np.ceil(H / S)))[:H]
    nrmse = np.sqrt(np.mean((y - point) ** 2)) / (np.mean(np.abs(y)) or 1e-10)
    se = np.mean(np.abs(y - naive)); fe = np.mean(np.abs(y - point))
    mase = np.nan if se == 0 or fe / se > 100 else fe / se
    mq = sum(ql(y, qs[:, i], q).sum() for i, q in enumerate(Q)); nq = sum(ql(y, naive, q).sum() for q in Q)
    ncrps = np.nan if nq == 0 or mq / nq > 100 else mq / nq
    picp = np.mean((y >= qs[:, 0]) & (y <= qs[:, 2]))
    return nrmse, mase, ncrps, picp, np.sqrt(np.mean((y - naive) ** 2)) / (np.mean(np.abs(y)) or 1e-10)

def score(path):
    man = {s["id"]: s for s in json.load(open(ROOT / "prepared/manifest.json"))}
    fc = pl.read_csv(path, infer_schema_length=None)
    # numbers polars cannot infer (e.g. subnormal values) must not turn a column into text
    fc = fc.with_columns([pl.col(c).cast(pl.Float64, strict=True) for c in ("y", "mean", "sd", "q0.1", "q0.5", "q0.9")])
    rows = []
    cache = {}
    for (sid, c, h, sh), g in fc.filter(pl.col("error").is_null()).group_by(
            ["series", "context_length", "horizon", "shift"], maintain_order=True):
        if sid not in cache:
            cache[sid] = pl.read_csv(ROOT / "export" / f"{sid}.csv")["y"].to_numpy()
        yall = cache[sid]; n = len(yall) - sh
        ctx = min(c, n - h)
        g = g.sort("step")
        y = g["y"].to_numpy()
        assert np.allclose(y, yall[n - h:n])
        m = metrics(y, g.select("q0.1", "q0.5", "q0.9").to_numpy(), yall[n - h - ctx:n - h], g[POINT].to_numpy())
        rows.append(dict(series=sid, context_length=c, horizon=h, shift_forecast_start=sh,
                         NRMSE=m[0], MASE=m[1], nCRPS=m[2], PICP=m[3], snaive_NRMSE=m[4],
                         data_class=man[sid]["data_class"], upstream_dataset=man[sid].get("upstream_dataset"),
                         target_column=man[sid]["target"], has_weather_in_upstream=man[sid]["has_gps"]))
    return pl.DataFrame(rows)

def main():
    r = score(sys.argv[1]).with_columns(pl.lit(MODEL).alias("model"))
    label = sys.argv[2] if len(sys.argv) > 2 else Path(sys.argv[1]).stem
    r.write_parquet(ROOT / "results" / f"scores_{label}.parquet")
    up = pl.read_parquet(ROOT / "upstream_results_main.parquet").filter(pl.col("mode") != "univariate")
    up = up.with_columns((pl.col("model") + "/" + pl.col("mode")).alias("model"))
    keys = ["upstream_dataset", "target_column", "context_length", "horizon", "shift_forecast_start"]
    j = r.drop("model").join(up.rename({"dataset": "upstream_dataset"}).select(keys + ["model", "NRMSE", "nCRPS"]),
                             on=keys, suffix="_up")
    pl.Config.set_tbl_rows(40)
    print_paired(r, j)

def print_paired(r, j):
    """Median metrics per model over the windows every compared model has."""
    out = []
    for weather, grp in [(None, "all matched series (models covering every series)"),
                         (False, "calendar-only series (upstream had no weather either)"),
                         (True, "series where upstream models also had NWP weather")]:
        jj = j if weather is None else j.filter(pl.col("has_weather_in_upstream") == weather)
        if weather is None:  # only models present on every series
            full = jj.group_by("model").agg(pl.col("series").n_unique().alias("ns")).filter(pl.col("ns") == jj["series"].n_unique())
            jj = jj.filter(pl.col("model").is_in(full["model"].implode()))
        if jj.height == 0:
            continue
        w = ["series", "context_length", "horizon", "shift_forecast_start"]
        models = jj["model"].unique().to_list()
        nper = jj.group_by(w).agg(pl.col("model").n_unique().alias("k"))
        common = nper.filter(pl.col("k") == len(models)).select(w)
        cr = r.join(common, on=w).select(pl.lit(MODEL).alias("model"), "NRMSE", "nCRPS")
        up = jj.join(common, on=w).select("model", pl.col("NRMSE_up").alias("NRMSE"), pl.col("nCRPS_up").alias("nCRPS"))
        tab = (pl.concat([cr, up]).group_by("model")
               .agg(pl.len().alias("windows"), pl.col("NRMSE").median().alias("median_NRMSE"),
                    pl.col("nCRPS").median().alias("median_nCRPS")).sort("median_NRMSE"))
        print(f"--- {grp}: {common['series'].n_unique()} series, {common.height} windows")
        print(tab)
        out.append(tab.with_columns(pl.lit(grp).alias("group")))
        if weather is None:
            both = pl.concat([r.join(common, on=w).select(w + ["data_class", pl.lit(MODEL).alias("model"), "NRMSE"]),
                              jj.join(common, on=w).select(w + ["data_class", "model", pl.col("NRMSE_up").alias("NRMSE")])])
            by_class = both.group_by("data_class", "model").agg(pl.col("NRMSE").median()).pivot(on="model", index="data_class", values="NRMSE").sort("data_class")
            print("median NRMSE per data class:"); print(by_class)
            by_class.write_csv(ROOT / "results" / "nrmse_by_class.csv")
            # mean rank per window (lower is better), as the paper's Nemenyi ranks
            ranks = both.with_columns(pl.col("NRMSE").rank().over(w).alias("rank")).group_by("model").agg(pl.col("rank").mean()).sort("rank")
            print("mean rank per window (NRMSE):"); print(ranks)
    pl.concat(out).write_csv(ROOT / "results" / "paired_summary.csv")


if __name__ == "__main__":
    main()
