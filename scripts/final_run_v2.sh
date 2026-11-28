#!/usr/bin/env bash
# Frozen model v2 (chosen on the development split, scripts/dev_runs_v2.sh):
# BART (calendar + weather) -> state space on the residuals (slow level +
# AR(1) + daily/weekly Fourier), transform and interval width per (series,
# context) on pre-evaluation validation data. Horizon weather = the ECMWF
# run available at each forecast origin (upstream "nwp" mode).
set -e
cd "$(dirname "$0")/.."
RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-8} FETS_MODEL=ar FETS_TRANSFORMS=none,log FETS_WEATHER=const FETS_BART=1 FETS_CALIBRATE=1 \
  fets-credentia/target/release/fets-credentia export forecasts/final_v2.csv 2> forecasts/final_v2.log
echo done
