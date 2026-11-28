#!/usr/bin/env bash
# Frozen model v4 (dev split round 4, variant J): v3 + the hourly Open-Meteo
# weather interpolated linearly to the 15-min grid. Only series with GPS
# weather change, so only those are forecast, plus one series without
# weather as a control that must equal v3 exactly; the rest is v3's output.
set -e
cd "$(dirname "$0")/.."
GPS=$(.venv/bin/python -c "import json; print(' '.join(s['id'] for s in json.load(open('prepared/manifest.json')) if s.get('weather')=='gps_nwp' and s.get('upstream_dataset')))")
RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-8} FETS_MODEL=ar FETS_TRANSFORMS=none,log FETS_WEATHER=const FETS_BART=1 FETS_CALIBRATE=1 \
  FETS_PHI=0.9,0.95,0.98,0.995 FETS_HETERO=select FETS_WXINTERP=1 \
  fets-credentia/target/release/fets-credentia export forecasts/final_v4_gps.csv $GPS Industrial_VEA_2_Agg_Profiles_2_random_loads 2> forecasts/final_v4.log
.venv/bin/python - <<'PY'
import polars as pl
new = pl.read_csv('forecasts/final_v4_gps.csv', infer_schema_length=None)
old = pl.read_csv('forecasts/final_v3.csv', infer_schema_length=None)
k = ['series', 'context_length', 'horizon', 'shift', 'step']
ctl = 'Industrial_VEA_2_Agg_Profiles_2_random_loads'
a = new.filter(pl.col('series') == ctl).sort(k); b = old.filter(pl.col('series') == ctl).sort(k)
diff = (a['q0.5'] - b['q0.5']).abs().max()
print('control max |q50 v4 - v3|:', diff)
assert diff < 1e-9, 'control differs from v3: not deterministic'
keep = old.filter(~pl.col('series').is_in(new['series'].unique().implode()))
pl.concat([keep, new.select(old.columns)]).write_csv('forecasts/final_v4.csv')
PY
.venv/bin/python -W ignore scripts/score.py forecasts/final_v4.csv final_v4 > results/final_v4_summary.txt 2>&1
.venv/bin/python -W ignore scripts/winloss.py results/scores_final_v4.parquet > results/final_v4_winloss.txt 2>&1
cp results/winloss_vs_chronos2.csv results/winloss_vs_chronos2_v4.csv
echo done
