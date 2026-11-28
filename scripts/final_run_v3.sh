#!/usr/bin/env bash
# Frozen model v3 (chosen on the development split, scripts/dev_runs_v3.sh,
# variant I): v2 + AR(1) coefficient and time-of-day spread picked per
# (series, context) on pre-evaluation validation windows. Per-point weather
# (variant F) was rejected on dev.
set -e
cd "$(dirname "$0")/.."
RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-8} FETS_MODEL=ar FETS_TRANSFORMS=none,log FETS_WEATHER=const FETS_BART=1 FETS_CALIBRATE=1 \
  FETS_PHI=0.9,0.95,0.98,0.995 FETS_HETERO=select \
  fets-credentia/target/release/fets-credentia export forecasts/final_v3.csv 2> forecasts/final_v3.log
.venv/bin/python -W ignore scripts/score.py forecasts/final_v3.csv final_v3 > results/final_v3_summary.txt 2>&1
.venv/bin/python -W ignore scripts/winloss.py results/scores_final_v3.parquet > results/final_v3_winloss.txt 2>&1
cp results/winloss_vs_chronos2.csv results/winloss_vs_chronos2_v3.csv
echo done
