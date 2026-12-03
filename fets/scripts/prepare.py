"""Export each publishable FETS series as the upstream loader sees it.

Uses upstream's StandardDataLoader (shift=0) so rows, gap filling and calendar
covariates match the benchmark exactly. Windows are cut later as
df[:len-shift][-(ctx+h):]. Weather covariates are not in the Zenodo release
and are not added here.
"""
import importlib, json, re, sys
from pathlib import Path
import polars as pl, yaml

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "upstream"
sys.path.insert(0, str(UP))
loader = importlib.import_module("0_data.loader")
BASE = str(ROOT / "data" / "published")

cfg = yaml.safe_load(open(UP / "3_config/2_multi_run_config/config_energy_bench_pub.yaml"))
manifest = []
for ds in cfg["dataset_configs"]:
    ds = json.loads(json.dumps(ds).replace("{base_path}", BASE))
    if not Path(ds["data_path"]).exists():
        continue
    ld = loader.StandardDataLoader(
        data_path=ds["data_path"], target_column=ds["target_column"],
        covariate_data_paths=ds.get("covariate_data_paths"))
    df = ld.load(0)
    tgt = str(ds["target_column"])
    covs = [c for c in (ld.covariate_columns or []) if c in df.columns]
    out = df.select(["timestamp", tgt] + covs).rename({tgt: "y"})
    sid = re.sub(r"[^A-Za-z0-9]+", "_", f"{ds['dataset_result_name']}_{ds.get('target_column_result_name', ds['target_column'])}").strip("_")
    out.write_parquet(ROOT / "prepared" / f"{sid}.parquet")
    up_path = ds["data_path"].replace(BASE, "")
    manifest.append(dict(id=sid, data_class=ds["data_class"], dataset=ds["dataset_result_name"],
                         target=tgt, target_name=ds.get("target_column_result_name", tgt),
                         rel_path=up_path, n=out.height, covariates=covs,
                         has_gps=bool(ds.get("gps_coordinates")),
                         freq_min=int((out["timestamp"][1] - out["timestamp"][0]).total_seconds() // 60)))
    print(f"{sid}: n={out.height} covs={len(covs)} gps={manifest[-1]['has_gps']}")
json.dump(manifest, open(ROOT / "prepared" / "manifest.json", "w"), indent=1)
print(len(manifest), "series")
