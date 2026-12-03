"""Attach the upstream result key (dataset path, target) to each prepared series."""
import json
from pathlib import Path
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
m = json.load(open(ROOT / "prepared/manifest.json"))
a = pl.read_parquet(ROOT / "upstream_results_main.parquet")
keys = a.select("dataset", "target_column").unique()
for s in m:
    fn = Path(s["rel_path"]).name
    cand = keys.filter((pl.col("target_column") == s["target"]) & pl.col("dataset").str.ends_with("/" + fn))
    if fn == "public_power.parquet":
        cc = "de" if s["id"].startswith("ENTSO") else s["id"][:2].lower()
        cand = cand.filter(pl.col("dataset").str.contains(f"/{cc}/power/"))
    s["upstream_dataset"] = cand["dataset"][0] if cand.height == 1 else None
    print(s["id"][:55].ljust(55), s["upstream_dataset"] is not None)
json.dump(m, open(ROOT / "prepared/manifest.json", "w"), indent=1)
