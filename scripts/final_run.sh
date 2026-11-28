#!/usr/bin/env bash
# The frozen model (chosen on the development split): slow level + AR(1),
# transform picked per (series, context) on pre-evaluation validation data.
# Full FETS grid: 30 public series x contexts 672/2000/8000 x horizons
# 96/192/288 x 35 shifts (5500..1001 step 132).
set -e
cd "$(dirname "$0")/.."
RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-8} FETS_MODEL=ar FETS_TRANSFORMS=none,log fets-credentia/target/release/fets-credentia export forecasts/final.csv 2> forecasts/final.log
echo done
