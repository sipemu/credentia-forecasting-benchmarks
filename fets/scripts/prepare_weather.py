"""Weather covariates for the forecasting driver, exactly as upstream builds them.

For every series with GPS points (and not `nwp_excluded`), upstream's
`gps_weather.apply_gps_weather` gives per GPS point the Open-Meteo weather:
the historical forecast ("hist_fc") over the context and, in the main
benchmark's "nwp" mode, the ECMWF IFS run available at the forecast origin
(>= 9 h old) over the horizon. We aggregate the points into a few features:

  temp, hdd = max(16 - T, 0), cdd = max(T - 22, 0), ghi, dni,
  wind (hub height, mean of 80/120 m), wind2, wind3 (cube capped at 15 m/s)

Outputs per series (rows matched to export/<id>.csv by timestamp):
  export/<id>.weather.csv  hist_fc features on every row (contexts; and the
                           horizons of the dev split, where no ECMWF runs exist)
  export/<id>.nwp.csv      shift, horizon, step + features of the ECMWF run
                           for every evaluation window's horizon
  export/<id>.wxpts.csv,   the same per GPS point (raw gp{i}_{var} columns),
  export/<id>.nwppts.csv   for BART

Series that ship their own weather (Energy Forecasting Competition: DWD NWP;
PV Hong Kong: station measurements) get those columns, as upstream's models
did, in export/<id>.weather.csv only.
"""
import functools, importlib, json, sys
from pathlib import Path
import polars as pl, yaml

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "upstream"
sys.path.insert(0, str(UP))
BASE = str(ROOT / "data" / "published")
gw = importlib.import_module("0_data.gps_weather")
OM = Path(BASE) / "Weather_OpenMeteo"
gw.HISTFC_DIR, gw.ERA5_DIR, gw.RUN_DIR = OM / "_histfc_full", OM / "_era5_full", OM / "_ecmwf_single_runs"

# cache the point files: every window reads the same few files
_read = pl.read_parquet
gw.pl.read_parquet = functools.lru_cache(maxsize=None)(lambda p, *a, **k: _read(p, *a, **k))
_point = gw._read_point_file
gw._read_point_file = functools.lru_cache(maxsize=None)(
    lambda d, pre, lat, lon, variables=tuple(gw.WEATHER_VARS): _point(d, pre, lat, lon, list(variables)))

SHIFTS = list(range(5500, 1000, -132))
HORIZONS = [96, 192, 288]
CAP = 15.0 * 3.6  # 15 m/s in km/h (Open-Meteo's wind unit)
FEATURES = ["temp", "hdd", "cdd", "ghi", "dni", "wind", "wind2", "wind3"]

cfg = yaml.safe_load(open(UP / "3_config/2_multi_run_config/config_energy_bench_pub.yaml"))
entries = {}
for ds in cfg["dataset_configs"]:
    ds = json.loads(json.dumps(ds).replace("{base_path}", BASE))
    entries[(ds["data_path"], str(ds["target_column"]))] = ds


def features(df: pl.DataFrame) -> pl.DataFrame:
    """Aggregate the gp{i}_* columns over the GPS points."""
    pts = sorted({int(c.split("_")[0][2:]) for c in df.columns if c.startswith("gp")})
    mean = lambda e: pl.mean_horizontal([e(i) for i in pts])
    T = lambda i: pl.col(f"gp{i}_temperature_2m")
    W = lambda i: (pl.col(f"gp{i}_wind_speed_80m") + pl.col(f"gp{i}_wind_speed_120m")) / 2
    return df.select(
        "timestamp",
        mean(T).alias("temp"),
        mean(lambda i: (16 - T(i)).clip(lower_bound=0)).alias("hdd"),
        mean(lambda i: (T(i) - 22).clip(lower_bound=0)).alias("cdd"),
        mean(lambda i: pl.col(f"gp{i}_shortwave_radiation_instant")).alias("ghi"),
        mean(lambda i: pl.col(f"gp{i}_direct_radiation_instant")).alias("dni"),
        mean(W).alias("wind"),
        mean(lambda i: W(i) ** 2).alias("wind2"),
        mean(lambda i: W(i).clip(upper_bound=CAP) ** 3).alias("wind3"),
    )


class Cfg(dict):
    __getattr__ = dict.get


def main():
    man = json.load(open(ROOT / "prepared/manifest.json"))
    for s in man:
        exp = pl.read_csv(ROOT / "export" / f"{s['id']}.csv").with_columns(
            pl.from_epoch(pl.col("epoch_min") * 60, time_unit="s").dt.replace_time_zone("UTC")
            .dt.cast_time_unit("ms").alias("timestamp"))
        df = pl.read_parquet(ROOT / "prepared" / f"{s['id']}.parquet")
        ds = entries[(BASE + s["rel_path"], s["target"])]
        s["weather"] = None
        own = [c for c in s["covariates"] if any(k in c for k in ("_t_dwd", "irradiance", "Temp_Degree"))]
        if ds.get("gps_coordinates") and not ds.get("nwp_excluded"):
            gw._dataset_entry = lambda *_a, ds=ds: ds
            dcfg = Cfg(data_path=ds["data_path"], target_column=ds["target_column"])
            hist, _ = gw.apply_gps_weather(df.select("timestamp", "y"), [], dcfg, horizon=1, weather_source="hist_fc")
            hf = features(hist)
            gp = [c for c in hist.columns if c.startswith("gp")]
            nwp_rows, pts_rows = [], []
            for sh in SHIFTS:
                for h in HORIZONS:
                    w, _ = gw.apply_gps_weather(df.select("timestamp", "y").slice(0, df.height - sh), [], dcfg,
                                                horizon=h, weather_source="nwp", context_length=8000)
                    f = features(w)
                    # sanity: the context part is hist_fc
                    chk = f.slice(f.height - h - 96, 96).join(hf, on="timestamp", suffix="_h")
                    assert all((chk[c] - chk[c + "_h"]).abs().max() < 1e-9 for c in FEATURES), (s["id"], sh, h)
                    tags = [pl.lit(sh).alias("shift"), pl.lit(h).alias("horizon"), pl.int_range(h).alias("step")]
                    nwp_rows.append(f.tail(h).with_columns(tags))
                    pts_rows.append(w.select(gp).tail(h).with_columns(tags))
            pl.concat(pts_rows).select(["shift", "horizon", "step"] + gp).write_csv(ROOT / "export" / f"{s['id']}.nwppts.csv")
            (exp.select("timestamp").join(hist.select(["timestamp"] + gp), on="timestamp", how="left").drop("timestamp")
             .fill_null(strategy="forward").fill_null(strategy="backward").write_csv(ROOT / "export" / f"{s['id']}.wxpts.csv"))
            pl.concat(nwp_rows).select(["shift", "horizon", "step"] + FEATURES).write_csv(ROOT / "export" / f"{s['id']}.nwp.csv")
            s["weather"] = "gps_nwp"
        elif own:
            hf = df.select(["timestamp"] + own)
            s["weather"] = "own_columns"
        else:
            print(f"{s['id']}: no weather")
            continue
        out = exp.select("timestamp").join(hf, on="timestamp", how="left").drop("timestamp")
        nulls = out.null_count().row(0)
        # first export row with real weather (rows before it are filled in)
        valid = out.select(pl.all_horizontal(pl.all().is_not_null()).alias("ok"))["ok"]
        first = int(valid.arg_true()[0]) if valid.any() else out.height
        (ROOT / "export" / f"{s['id']}.wxstart").write_text(str(first))
        out.fill_null(strategy="forward").fill_null(strategy="backward").write_csv(ROOT / "export" / f"{s['id']}.weather.csv")
        print(f"{s['id']}: {s['weather']} {out.width} features, nulls before fill {max(nulls)}")
    json.dump(man, open(ROOT / "prepared/manifest.json", "w"), indent=1)


if __name__ == "__main__":
    main()
