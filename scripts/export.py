"""Write the tail of each prepared series as a plain CSV for the forecasting driver.

The last rows cover every FETS window (shift <= 5500, context <= 8000,
horizon <= 288). Columns: y, minute of day, weekday (0 = Monday), holiday.
"""
import json
from pathlib import Path
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
TAIL = 60_000  # dev windows (shift <= 8100) and a year of training history before them
out = ROOT / "export"
out.mkdir(exist_ok=True)
for s in json.load(open(ROOT / "prepared/manifest.json")):
    d = pl.read_parquet(ROOT / "prepared" / f"{s['id']}.parquet").tail(TAIL)
    hol = next((c for c in ("is_holiday", "is_holiday_or_sunday_1") if c in d.columns), None)
    ts = pl.col("timestamp").dt.convert_time_zone("Europe/Berlin")
    d.select(
        pl.col("y").cast(pl.Float64),
        (ts.dt.hour().cast(pl.Int32) * 60 + ts.dt.minute().cast(pl.Int32)).alias("minute"),
        (ts.dt.weekday() - 1).alias("weekday"),
        (pl.col(hol).cast(pl.Float64).fill_null(0) if hol else pl.lit(0.0)).alias("holiday"),
        (pl.col("timestamp").dt.epoch("s") // 60).alias("epoch_min"),
    ).write_csv(out / f"{s['id']}.csv")
print("ok")
