"""Per series: credentia vs Chronos-2 (and the best published model) on
identical windows. win / par / lose by median NRMSE (±5 % = par).

Usage: winloss.py scores.parquet
"""
import sys
from pathlib import Path
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
k = ["upstream_dataset", "target_column", "context_length", "horizon", "shift_forecast_start"]
r = pl.read_parquet(sys.argv[1]).filter(pl.col("upstream_dataset").is_not_null())
up = (pl.read_parquet(ROOT / "upstream_results_main.parquet").filter(pl.col("mode") != "univariate")
      .with_columns((pl.col("model") + "/" + pl.col("mode")).alias("model")).rename({"dataset": "upstream_dataset"}))
j = r.select(k + ["series", "data_class", "NRMSE", "nCRPS"]).join(up.select(k + ["model", "NRMSE", "nCRPS"]), on=k, suffix="_up")
c2 = j.filter(pl.col("model") == "chronos2/covariate")
per = c2.group_by("series", "data_class").agg(
    pl.len().alias("windows"),
    pl.col("NRMSE").median().alias("cred"), pl.col("NRMSE_up").median().alias("chronos2"),
    (pl.col("NRMSE") < pl.col("NRMSE_up")).mean().alias("win_rate"),
    pl.col("nCRPS").median().alias("cred_nCRPS"), pl.col("nCRPS_up").median().alias("c2_nCRPS"))
best = (j.group_by("series", "model").agg(pl.col("NRMSE_up").median().alias("m"))
        .sort("m").group_by("series").agg(pl.col("model").first().alias("best_model"), pl.col("m").first().alias("best")))
per = per.join(best, on="series").with_columns(
    ((pl.col("cred") / pl.col("chronos2") - 1) * 100).round(1).alias("vs_c2_%"),
    pl.when(pl.col("cred") < 0.95 * pl.col("chronos2")).then(pl.lit("WIN"))
      .when(pl.col("cred") <= 1.05 * pl.col("chronos2")).then(pl.lit("par")).otherwise(pl.lit("lose")).alias("verdict"),
    (pl.col("cred") <= pl.col("best")).alias("beats_all"))
pl.Config.set_tbl_rows(40); pl.Config.set_tbl_width_chars(250); pl.Config.set_fmt_str_lengths(45)
out = per.select("verdict", "data_class", "series", "windows", pl.col("cred").round(3), pl.col("chronos2").round(3), "vs_c2_%",
                 pl.col("win_rate").round(2), pl.col("cred_nCRPS").round(3), pl.col("c2_nCRPS").round(3),
                 "best_model", pl.col("best").round(3), "beats_all").sort("vs_c2_%")
print(out)
out.write_csv(ROOT / "results" / "winloss_vs_chronos2.csv")
print(per.group_by("verdict").len())
