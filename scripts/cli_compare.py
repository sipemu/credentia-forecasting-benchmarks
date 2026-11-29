#!/usr/bin/env python
"""Compare a CLI-pipeline forecast file (scripts/cli_run.py) with the harness
(fets-credentia) on the same windows: per window NRMSE and nCRPS (score.py's
score()), the max |q0.5| difference; and the medians per (ctx, h).

Usage: .venv/bin/python scripts/cli_compare.py <cli.parquet|csv> <harness.csv>
"""
import sys
import tempfile
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import score  # noqa: E402

KEYS = ["series", "context_length", "horizon", "shift"]


def as_csv(path: str) -> str:
    if path.endswith(".parquet"):
        tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False).name
        pl.read_parquet(path).write_csv(tmp)
        return tmp
    return path


def main():
    cli_path, ref_path = sys.argv[1], sys.argv[2]
    cli, ref = as_csv(cli_path), as_csv(ref_path)
    sk = ["series", "context_length", "horizon", "shift_forecast_start"]
    sc = score(cli).select(sk + ["NRMSE", "nCRPS"])
    sr = score(ref).select(sk + ["NRMSE", "nCRPS"])
    j = sr.join(sc, on=sk, suffix="_cli")
    a = pl.read_csv(cli, infer_schema_length=None)
    b = pl.read_csv(ref, infer_schema_length=None).filter(pl.col("series").is_in(a["series"].unique().to_list()))
    d = b.join(a, on=KEYS + ["step"], suffix="_cli").group_by(KEYS).agg(
        (pl.col("q0.5") - pl.col("q0.5_cli")).abs().max().alias("max_abs_dq50"),
        (pl.col("mean") - pl.col("mean_cli")).abs().max().alias("max_abs_dmean"),
        (pl.col("sd") - pl.col("sd_cli")).abs().max().alias("max_abs_dsd"),
    ).rename({"shift": "shift_forecast_start"})
    j = j.join(d, on=sk).sort(sk)
    pl.Config.set_tbl_rows(100)
    pl.Config.set_tbl_cols(20)
    pl.Config.set_tbl_width_chars(200)
    print(f"{j.height} windows (harness {sr.height}, cli {sc.height})")
    print(j)
    print(j.group_by(["context_length", "horizon"]).agg(
        pl.col("NRMSE").median().alias("NRMSE_harness"), pl.col("NRMSE_cli").median(),
        pl.col("nCRPS").median().alias("nCRPS_harness"), pl.col("nCRPS_cli").median(),
        pl.col("max_abs_dq50").max(),
    ).sort(["context_length", "horizon"]))
    print("overall max |dq50| =", j["max_abs_dq50"].max(), " max |dNRMSE| =",
          (j["NRMSE"] - j["NRMSE_cli"]).abs().max(), " max |dnCRPS| =", (j["nCRPS"] - j["nCRPS_cli"]).abs().max())


if __name__ == "__main__":
    main()
