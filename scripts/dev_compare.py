"""Compare model variants on the development split (pre-evaluation windows).

Reads only credentia forecasts; published upstream results are not touched.
"""
import glob, sys
from pathlib import Path
import polars as pl
from score import score

ROOT = Path(__file__).resolve().parents[1]
rows = []
for f in sorted(glob.glob(str(ROOT) + ("/forecasts/" + (sys.argv[1] if len(sys.argv) > 1 else "devsplit_") + "*.csv"))):
    r = score(f)
    rows.append(r.with_columns(pl.lit(Path(f).stem.removeprefix(sys.argv[1] if len(sys.argv) > 1 else "devsplit_")).alias("variant")))
d = pl.concat(rows)
import json
wx = {m["id"]: m.get("weather") is not None for m in json.load(open(ROOT / "prepared/manifest.json"))}
d = d.with_columns(pl.col("series").replace_strict(wx).alias("has_weather"))
pl.Config.set_tbl_rows(50)
agg = lambda g: g.agg(pl.len().alias("windows"), pl.col("NRMSE").median().alias("med_NRMSE"),
                      pl.col("nCRPS").median().alias("med_nCRPS"), pl.col("MASE").median().alias("med_MASE"),
                      pl.col("PICP").mean().alias("PICP"))
print(agg(d.group_by("variant")).sort("med_nCRPS"))
print(agg(d.group_by("variant", "has_weather")).sort("has_weather", "med_nCRPS"))
print("seasonal-naive median NRMSE on dev:", d.filter(pl.col("variant") == d["variant"][0])["snaive_NRMSE"].median())
