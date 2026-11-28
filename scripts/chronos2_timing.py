"""Time Chronos-2 forecasts (covariate mode, FETS wrapper, CPU) per window."""
import sys, time, importlib
sys.argv = [sys.argv[0]]
sys.path.insert(0, "scripts")
import chronos2_reproduce as r
import torch, polars as pl, json, yaml
from pathlib import Path

def main():
    threads = int(__import__("os").environ.get("T", "1"))
    torch.set_num_threads(threads)
    cfg = yaml.safe_load(open(r.UP / "3_config/2_multi_run_config/config_energy_bench_pub.yaml"))
    ds = next(json.loads(json.dumps(d).replace("{base_path}", r.BASE)) for d in cfg["dataset_configs"] if d["data_path"].endswith("Load DE/public_power.parquet"))
    ld = r.loader.StandardDataLoader(data_path=ds["data_path"], target_column=ds["target_column"], covariate_data_paths=ds.get("covariate_data_paths"))
    full = ld.load(0); covs0 = [c for c in ld.covariate_columns if c in full.columns]
    model = r.c2mod.Chronos2Model(checkpoint="amazon/chronos-2", device_map="cpu", quantiles=[0.1, 0.5, 0.9])
    H = 192
    for ctx in (672, 2000, 8000):
        times = []
        for sh in (5500, 3256, 1012):
            df = full.slice(0, full.height - sh)
            r.gw._dataset_entry = lambda *_a: ds
            df, covs = r.gw.apply_gps_weather(df, list(covs0), r.Cfg(data_path=ds["data_path"], target_column=ds["target_column"]), horizon=H, weather_source="nwp", context_length=ctx)
            c, hz = df[-(ctx + H):-H], df[-H:]
            t = time.perf_counter()
            model.forecast(c[[ds["target_column"]] + covs], horizon=H, mode="covariate", future_df=hz[covs], target_column=ds["target_column"], covariate_columns=covs)
            times.append(time.perf_counter() - t)
        print(f"threads={threads} ctx={ctx} covariates={len(covs)} seconds per window: {sorted(times)[1]:.2f} (median of 3)", flush=True)

main()
