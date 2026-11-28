"""Approximate location (lat, lon) per series for solar geometry, written as
export/<id>.loc. Series with GPS points: the centroid of their points from
upstream's config. The others: the documented region of the dataset; the
Energy Forecasting Competition (GB sites, exact location not published) is
assumed in central England."""
import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
BASE = str(ROOT / "data" / "published")
cfg = yaml.safe_load(open(ROOT / "upstream/3_config/2_multi_run_config/config_energy_bench_pub.yaml"))
gps = {}
for ds in cfg["dataset_configs"]:
    if ds.get("gps_coordinates"):
        pts = ds["gps_coordinates"]
        gps[(ds["data_path"].replace("{base_path}", BASE), str(ds["target_column"]))] = (
            sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
REGION = {  # documented region of the dataset
    "Industrial_VEA": (51.2, 10.4),            # German industrial loads (VEA)
    "Mobilitaet": (51.2, 10.4),                # German public charging
    "UrbanEV": (22.54, 114.06),                # Shenzhen
    "UK_Residential": (52.5, -1.5),            # UK residential charging
    "HEAPO": (47.38, 8.54),                    # Zurich area
    "Household_Lower_Saxony": (52.6, 9.8),     # Lower Saxony
    "PV_Hong_Kong": (22.30, 114.17),           # Hong Kong
    "Energy_Forecasting_Competition": (53.0, -1.5),  # GB, assumed central England
    "Hill_of_Towie": (57.5, -3.0),             # Scotland
}
man = json.load(open(ROOT / "prepared/manifest.json"))
for s in man:
    key = (BASE + s["rel_path"], s["target"])
    loc = gps.get(key) or next((v for k, v in REGION.items() if s["id"].startswith(k)), None)
    if loc is None:
        print("no location:", s["id"]); continue
    (ROOT / "export" / f"{s['id']}.loc").write_text(f"{loc[0]:.4f} {loc[1]:.4f}\n")
    print(f"{s['id'][:50]:50} {loc[0]:8.3f} {loc[1]:8.3f}")
