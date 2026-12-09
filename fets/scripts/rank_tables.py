"""credentia against every published FETS model on identical windows: median
NRMSE and nCRPS and the mean rank by NRMSE per window, for all matched series
(the models with results on every series) and for the series with weather
(every model). The README's two result tables.

Usage: rank_tables.py results/scores_<label>.parquet [more own models' scores_*.parquet ...]
(each file's model name is its `model` column; the windows are the first file's)
"""
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "upstream" / "results"
NAMES = {
    "chronos2/covariate": "Chronos-2", "chronos2/univariate": "Chronos-2 (univariate)",
    "chronos2/training": "Chronos-2 fine-tuned", "flowstate/univariate": "FlowState (univariate)",
    "tabpfn/covariate": "TabPFN-TS", "timesfm/covariate": "TimesFM 2.5",
    "timesfm/univariate": "TimesFM 2.5 (univariate)", "tirex/univariate": "TiRex (univariate)",
    "tirex2/covariate": "TiRex-2", "tirex2/univariate": "TiRex-2 (univariate)",
    "toto/univariate": "Toto-2.0 (univariate)", "xgb_native_optuna/training": "XGBoost (Optuna)",
    "xgb_native_optuna_mo/training": "XGBoost multi-output (Optuna)",
    "xgb_native_optuna_cqr/training": "XGBoost + CQR (Optuna)",
    "rf_native_optuna/training": "Random forest (Optuna)",
    "rf_native_optuna_cqr/training": "Random forest + CQR (Optuna)",
}
KEYS = ["upstream_dataset", "target_column", "context_length", "horizon", "shift_forecast_start"]
W = ["series", "context_length", "horizon", "shift_forecast_start"]


def upstream() -> pl.DataFrame:
    """Published per-window scores: univariate, covariate with ECMWF weather
    (or none where the dataset has none), and the trained baselines with ECMWF."""
    frames = []
    for f in ("uni", "cov", "training"):
        d = pl.read_csv(UP / f"{f}_bench_all_results.csv", infer_schema_length=0)
        if f != "uni":
            d = d.filter(pl.col("weather_source").is_null() | (pl.col("weather_source") == "nwp"))
        frames.append(d.select(
            (pl.col("model") + "/" + pl.col("mode")).alias("model"), pl.col("dataset").alias("upstream_dataset"),
            "target_column", *[pl.col(c).cast(pl.Int64) for c in KEYS[2:]],
            pl.col("NRMSE").cast(pl.Float64), pl.col("nCRPS").cast(pl.Float64)))
    return pl.concat(frames).unique(["model"] + KEYS, keep="first")


def table(both: pl.DataFrame) -> pl.DataFrame:
    models = both["model"].unique()
    k = both.group_by(W).agg(pl.col("model").n_unique().alias("k"))
    both = both.join(k.filter(pl.col("k") == len(models)).select(W), on=W)
    both = both.with_columns(pl.col("NRMSE").rank().over(W).alias("rank"))
    return (both.group_by("model").agg(pl.col("NRMSE").median().alias("median_NRMSE"),
                                       pl.col("nCRPS").median().alias("median_nCRPS"),
                                       pl.col("rank").mean().alias("mean_rank"), pl.len().alias("windows"))
            .sort("mean_rank").with_columns(pl.col("model").replace(NAMES)))


def main():
    own = [pl.read_parquet(f).filter(pl.col("upstream_dataset").is_not_null()) for f in sys.argv[1:]]
    r = own[0]
    j = r.select(W + KEYS[:2] + ["has_weather_in_upstream"]).join(upstream(), on=KEYS)
    both = pl.concat([o.select(*W, pl.col("model").first().alias("model") if "model" in o.columns
                               else pl.lit("credentia").alias("model"), "NRMSE", "nCRPS") for o in own]
                     + [j.select(*W, "model", "NRMSE", "nCRPS")])
    names = [o["model"][0] if "model" in o.columns else "credentia" for o in own]
    pl.Config.set_tbl_rows(40)
    pl.Config.set_fmt_str_lengths(40)
    ns = r["series"].n_unique()
    cover = j.group_by("model").agg(pl.col("series").n_unique().alias("n")).filter(pl.col("n") == ns)["model"]
    t = table(both.filter(pl.col("model").is_in(cover.implode()) | pl.col("model").is_in(names)))
    print(f"--- all {ns} series ({t['windows'][0]} windows; the {t.height} models with results on every series)")
    print(t)
    wx = r.filter(pl.col("has_weather_in_upstream"))["series"].unique()
    t = table(both.filter(pl.col("series").is_in(wx.implode())))
    print(f"--- the {wx.len()} series with weather ({t['windows'][0]} windows; every model)")
    print(t)


if __name__ == "__main__":
    main()
