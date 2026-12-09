"""GIFT-Eval leaderboard from the published results (gift-eval GitHub,
results/<model>/all_results.csv and config.json), with credentia's test run
added. Aggregated as the leaderboard: per configuration MASE and CRPS
divided by the Seasonal_Naive's, geometric mean over the 97 configurations;
the rank is the mean over configurations of the model's rank by CRPS.

Models without all 97 configurations are left out; `testdata_leakage` and
`model_type` are reported from each model's config.json.

Usage: leaderboard.py [runs/<name>/scores.csv] [--extra name=path ...] [--out results/leaderboard.csv]
(--extra: more own models, e.g. anofox_ml=../anofox-ml/gift-eval/runs/test/results.csv; a file with
columns config, MASE, CRPS)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent.parent
RES = HERE / "data" / "upstream" / "results"


def published() -> pl.DataFrame:
    frames = []
    for d in sorted(RES.iterdir()):
        f = d / "all_results.csv"
        if not f.exists():
            continue
        cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
        df = pl.read_csv(f, infer_schema_length=0).select(
            "dataset", pl.col("eval_metrics/MASE[0.5]").cast(pl.Float64).alias("MASE"),
            pl.col("eval_metrics/mean_weighted_sum_quantile_loss").cast(pl.Float64).alias("CRPS"))
        frames.append(df.with_columns(pl.lit(d.name).alias("model"),
                                      pl.lit(cfg.get("model_type", "")).alias("model_type"),
                                      pl.lit(str(cfg.get("testdata_leakage", ""))).alias("testdata_leakage")))
    return pl.concat(frames).unique(["model", "dataset"], keep="first")


def table(all_: pl.DataFrame) -> pl.DataFrame:
    n = all_.filter(pl.col("model") == "Seasonal_Naive")["dataset"].n_unique()
    full = all_.group_by("model").agg(pl.col("dataset").n_unique().alias("k")).filter(pl.col("k") == n)["model"]
    d = all_.filter(pl.col("model").is_in(full.implode()))
    sn = d.filter(pl.col("model") == "Seasonal_Naive").select("dataset", pl.col("MASE").alias("m0"),
                                                                pl.col("CRPS").alias("c0"))
    d = d.join(sn, on="dataset").with_columns(
        (pl.col("MASE") / pl.col("m0")).alias("rMASE"), (pl.col("CRPS") / pl.col("c0")).alias("rCRPS"),
        pl.col("CRPS").rank("min").over("dataset").alias("rank"))
    return (d.group_by("model", "model_type", "testdata_leakage")
            .agg(pl.col("rMASE").log().mean().exp().alias("MASE"), pl.col("rCRPS").log().mean().exp().alias("CRPS"),
                 pl.col("rank").mean().alias("rank"), pl.len().alias("configs"))
            .sort("rank"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scores", nargs="?")
    ap.add_argument("--extra", action="append", default=[], help="name=path of another own model's scores")
    ap.add_argument("--out", default=str(HERE / "results" / "leaderboard.csv"))
    a = ap.parse_args()
    all_ = published()
    if a.scores:
        s = pl.read_csv(a.scores).select(pl.col("config").alias("dataset"), "MASE", "CRPS")
        all_ = pl.concat([all_, s.with_columns(pl.lit("credentia").alias("model"), pl.lit("statistical (Bayesian)")
                                               .alias("model_type"), pl.lit("No").alias("testdata_leakage"))],
                         how="diagonal_relaxed")
    for e in a.extra:
        name, path = e.split("=", 1)
        s = pl.read_csv(path).select(pl.col("config").alias("dataset"), "MASE", "CRPS")
        all_ = pl.concat([all_, s.with_columns(pl.lit(name).alias("model"), pl.lit("own run").alias("model_type"),
                                               pl.lit("No").alias("testdata_leakage"))], how="diagonal_relaxed")
    t = table(all_).with_row_index("position", offset=1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t.write_csv(a.out)
    pl.Config.set_tbl_rows(200)
    pl.Config.set_fmt_str_lengths(50)
    print(t)


if __name__ == "__main__":
    main()
