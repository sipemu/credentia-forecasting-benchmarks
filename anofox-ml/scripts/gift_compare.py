"""anofox_ml next to credentia and Chronos-2 on GIFT-Eval: per configuration CRPS and MASE
relative to the published Seasonal_Naive, the rank by CRPS among all models, and geometric means
by term and domain.

Usage (gift venv): gift_compare.py -> ../gift-eval/ranks_by_config.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent.parent
REPO = HERE.parent
sys.argv = sys.argv[:1]
sys.path.insert(0, str(REPO / "gift-eval" / "scripts"))
import leaderboard as L  # noqa: E402

PROPS = json.load(open(REPO / "gift-eval" / "data" / "upstream" / "notebooks" / "dataset_properties.json"))
all_ = L.published()
own = {"anofox_ml": HERE / "gift-eval" / "test_scores.csv", "credentia": REPO / "gift-eval" / "runs" / "test" / "scores.csv"}
for name, path in own.items():
    s = pl.read_csv(path).select(pl.col("config").alias("dataset"), "MASE", "CRPS")
    all_ = pl.concat([all_, s.with_columns(pl.lit(name).alias("model"), pl.lit("own").alias("model_type"),
                                           pl.lit("No").alias("testdata_leakage"))], how="diagonal_relaxed")
sn = all_.filter(pl.col("model") == "Seasonal_Naive").select("dataset", pl.col("MASE").alias("m0"), pl.col("CRPS").alias("c0"))
d = all_.join(sn, on="dataset").with_columns((pl.col("CRPS") / pl.col("c0")).alias("rCRPS"),
                                              (pl.col("MASE") / pl.col("m0")).alias("rMASE"),
                                              pl.col("CRPS").rank("min").over("dataset").alias("rank"))
w = d.filter(pl.col("model").is_in(["anofox_ml", "credentia", "Chronos-2"])).pivot(
    on="model", index="dataset", values=["rCRPS", "rMASE", "rank"])
w = w.with_columns(pl.col("dataset").str.split("/").list.get(0).alias("key"),
                   pl.col("dataset").str.split("/").list.get(2).alias("term"))
w = w.with_columns(pl.col("key").map_elements(lambda k: PROPS.get(k, {}).get("domain", "?"), return_dtype=pl.String).alias("domain"))
w.sort("rank_anofox_ml").write_csv(HERE / "gift-eval" / "ranks_by_config.csv")
geo = lambda c: pl.col(c).log().mean().exp().round(3)  # noqa: E731
pl.Config.set_tbl_rows(40)
pl.Config.set_tbl_width_chars(200)
for k in ("term", "domain"):
    print(w.group_by(k).agg(pl.len().alias("configs"), geo("rCRPS_anofox_ml"), geo("rCRPS_credentia"), geo("rCRPS_Chronos-2"),
                            geo("rMASE_anofox_ml"), geo("rMASE_credentia"),
                            (pl.col("rCRPS_anofox_ml") < pl.col("rCRPS_credentia")).sum().alias("beats_credentia")).sort("configs", descending=True))
print("worse than the naive (CRPS):", w.filter(pl.col("rCRPS_anofox_ml") > 1).sort("rCRPS_anofox_ml", descending=True)
      .select("dataset", "rCRPS_anofox_ml", "rCRPS_credentia").head(10))
print("best ranks:", w.sort("rank_anofox_ml").select("dataset", "rank_anofox_ml", "rCRPS_anofox_ml", "rCRPS_credentia").head(8))
