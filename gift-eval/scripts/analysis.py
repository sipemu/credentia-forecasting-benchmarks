"""Where credentia stands per configuration: its rank by CRPS among the 178
models with all 97 configurations, its CRPS relative to Chronos-2's, and the
medians by frequency, term, domain and the BART choice.

Usage: analysis.py runs/test/scores.csv  -> results/ranks_by_config.csv, printed groups
"""
import json
import sys
from pathlib import Path

import polars as pl

import leaderboard as L

HERE = Path(__file__).resolve().parent.parent
s = pl.read_csv(sys.argv[1]).select(pl.col("config").alias("dataset"), "MASE", "CRPS")
d = pl.concat([L.published(), s.with_columns(pl.lit("credentia").alias("model"))], how="diagonal_relaxed")
full = d.group_by("model").agg(pl.col("dataset").n_unique().alias("k")).filter(pl.col("k") == 97)["model"]
d = d.filter(pl.col("model").is_in(full.implode())).with_columns(
    pl.col("CRPS").rank("min").over("dataset").alias("rank"), pl.len().over("dataset").alias("models"))
props = json.load(open(HERE / "data" / "upstream" / "notebooks" / "dataset_properties.json"))
ch = json.load(open(HERE / "runs" / "validation_choices.json"))
c = (d.filter(pl.col("model") == "credentia").select("dataset", "rank", "models", "CRPS")
     .join(d.filter(pl.col("model") == "Chronos-2").select("dataset", pl.col("CRPS").alias("CRPS_Chronos2")), on="dataset")
     .with_columns((pl.col("CRPS") / pl.col("CRPS_Chronos2")).alias("vs_Chronos2"),
                   pl.col("dataset").str.split("/").list.get(1).alias("freq"),
                   pl.col("dataset").str.split("/").list.get(2).alias("term"),
                   pl.col("dataset").map_elements(lambda k: props.get(k.split("/")[0], {}).get("domain"),
                                                  return_dtype=pl.String).alias("domain"),
                   pl.col("dataset").map_elements(lambda k: ch[k]["bart"], return_dtype=pl.Boolean).alias("bart")))
c.sort("rank").write_csv(HERE / "results" / "ranks_by_config.csv")
pl.Config.set_tbl_rows(40)
for g in ["freq", "term", "domain", "bart"]:
    print(c.group_by(g).agg(pl.len().alias("configs"), pl.col("rank").median().alias("median_rank"),
                            pl.col("vs_Chronos2").log().mean().exp().round(3).alias("geo_vs_Chronos2"),
                            (pl.col("vs_Chronos2") < 1).sum().alias("beats_Chronos2")).sort("median_rank"))
