"""Reproduce Chronos-2 (covariate mode) forecasts for the report's windows with
upstream's own pipeline: StandardDataLoader -> shift -> apply_gps_weather
("nwp") -> context/horizon split -> Chronos2Model.forecast, as
energy_benchmark.py does. FETS publishes only per-window metrics; the NRMSE
of each reproduced window is printed next to the published one as a check.

Usage: .venv-chronos/bin/python scripts/chronos2_reproduce.py
Writes report/chronos2_forecasts.csv (series, window, step, q10, q50, q90, point).
"""
import functools, importlib, json, sys
from pathlib import Path
import numpy as np, polars as pl, yaml

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "upstream"
sys.path.insert(0, str(UP))
BASE = str(ROOT / "data" / "published")
loader = importlib.import_module("0_data.loader")
gw = importlib.import_module("0_data.gps_weather")
OM = Path(BASE) / "Weather_OpenMeteo"
gw.HISTFC_DIR, gw.ERA5_DIR, gw.RUN_DIR = OM / "_histfc_full", OM / "_era5_full", OM / "_ecmwf_single_runs"
c2mod = importlib.import_module("1_models.inference_chronos2")

SHIFTS, CTX, H = [5500, 3256, 1012], 2000, 192


class Cfg(dict):
    __getattr__ = dict.get


def main():
    cfg = yaml.safe_load(open(UP / "3_config/2_multi_run_config/config_energy_bench_pub.yaml"))
    entries = {}
    for ds in cfg["dataset_configs"]:
        ds = json.loads(json.dumps(ds).replace("{base_path}", BASE))
        entries[(ds["data_path"], str(ds["target_column"]))] = ds
    man = [m for m in json.load(open(ROOT / "prepared/manifest.json")) if m.get("upstream_dataset")]
    pub = pl.read_parquet(ROOT / "upstream_results_main.parquet").filter(
        pl.col("model") == "chronos2", pl.col("mode") == "covariate", pl.col("context_length") == CTX, pl.col("horizon") == H)
    model = c2mod.Chronos2Model(checkpoint="amazon/chronos-2", device_map="cpu", quantiles=[0.1, 0.5, 0.9])
    rows, checks = [], []
    for m in man:
        ds = entries[(BASE + m["rel_path"], m["target"])]
        ld = loader.StandardDataLoader(data_path=ds["data_path"], target_column=ds["target_column"],
                                       covariate_data_paths=ds.get("covariate_data_paths"))
        full = ld.load(0)
        covs0 = [c for c in (ld.covariate_columns or []) if c in full.columns]
        tgt = str(ds["target_column"])
        for sh in SHIFTS:
            df = full.slice(0, full.height - sh)
            covs = list(covs0)
            if ds.get("gps_coordinates"):
                gw._dataset_entry = lambda *_a, ds=ds: ds
                df, covs = gw.apply_gps_weather(df, covs, Cfg(data_path=ds["data_path"], target_column=ds["target_column"]),
                                                horizon=H, weather_source="nwp", context_length=CTX)
            ctx = min(CTX, df.height - H)
            context_df, horizon_df = df[-(ctx + H):-H], df[-H:]
            q, point = model.forecast(context_df[[tgt] + covs], horizon=H, mode="covariate", future_df=horizon_df[covs],
                                      target_column=tgt, covariate_columns=covs)
            q, point = q[0].numpy(), point[0].numpy()
            y = horizon_df[tgt].to_numpy().astype(float)
            nrmse = float(np.sqrt(np.mean((y - point) ** 2)) / (np.mean(np.abs(y)) or 1e-10))
            p = pub.filter(pl.col("dataset") == m["upstream_dataset"], pl.col("target_column") == m["target"],
                           pl.col("shift_forecast_start") == sh)["NRMSE"]
            checks.append(dict(series=m["id"], window=sh, nrmse_reproduced=nrmse, nrmse_published=p[0] if p.len() else None))
            print(f"{m['id'][:45]:45} shift {sh}: NRMSE reproduced {nrmse:.4f} published {p[0] if p.len() else float('nan'):.4f}", flush=True)
            for k in range(H):
                rows.append((m["id"], sh, k, float(q[k, 0]), float(q[k, 1]), float(q[k, 2]), float(point[k])))
    pl.DataFrame(rows, schema=["series", "window", "step", "q10", "q50", "q90", "point"], orient="row").write_csv(ROOT / "report/chronos2_forecasts.csv")
    pl.DataFrame(checks).write_csv(ROOT / "report/chronos2_check.csv")


if __name__ == "__main__":
    main()
