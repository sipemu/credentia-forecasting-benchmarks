"""Error by lead time on a forecasts file: per series, the NRMSE of the
steps in each lead bucket (normalized by the window's mean |y|, as NRMSE),
median over windows; and the same for the seasonal naive.

Usage: lead_time.py forecasts.csv [series ...]
"""
import sys
from pathlib import Path
import numpy as np, polars as pl

ROOT = Path(__file__).resolve().parents[1]
fc = pl.read_csv(sys.argv[1], infer_schema_length=None)
if len(sys.argv) > 2:
    fc = fc.filter(pl.col("series").is_in(sys.argv[2:]))
fc = fc.filter(pl.col("error").is_null(), pl.col("horizon") == 288)
buckets = [(0, 16, "0-4 h"), (16, 48, "4-12 h"), (48, 96, "12-24 h"), (96, 192, "1-2 d"), (192, 288, "2-3 d")]
rows = []
for (sid, c, sh), g in fc.group_by(["series", "context_length", "shift"]):
    y_all = pl.read_csv(ROOT / "export" / f"{sid}.csv")["y"].to_numpy()
    n = len(y_all) - sh
    g = g.sort("step")
    y, p = g["y"].to_numpy(), g["mean"].to_numpy()
    naive = np.tile(y_all[n - 288 - 96:n - 288], 3)
    scale = np.mean(np.abs(y)) or 1e-10
    for a, b, lab in buckets:
        rows.append(dict(series=sid, ctx=c, lead=lab, credentia=np.sqrt(np.mean((y[a:b] - p[a:b]) ** 2)) / scale,
                         snaive=np.sqrt(np.mean((y[a:b] - naive[a:b]) ** 2)) / scale))
d = pl.DataFrame(rows)
order = {lab: i for i, (_, _, lab) in enumerate(buckets)}
t = (d.group_by("series", "lead").agg(pl.col("credentia").median(), pl.col("snaive").median())
     .with_columns(pl.col("lead").replace_strict(order).alias("o")).sort("series", "o").drop("o"))
pl.Config.set_tbl_rows(60); pl.Config.set_fmt_str_lengths(40)
print(t.with_columns(pl.col("credentia").round(3), pl.col("snaive").round(3)))
