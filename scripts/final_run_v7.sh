#!/usr/bin/env bash
# Frozen model v7 (dev split round 9, variant R): v5 (training mode) with BART
# retrained per (series, shift) on up to a year of history ending at the
# shift's earliest forecast origin (len - shift - 288): rolling retraining,
# a category of its own (upstream's training baselines are trained once).
set -e
cd "$(dirname "$0")/.."
RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-8} FETS_MODEL=ar FETS_TRANSFORMS=none,log FETS_WEATHER=const FETS_BART=1 FETS_CALIBRATE=1 \
  FETS_PHI=0.9,0.95,0.98,0.995 FETS_HETERO=select FETS_WXINTERP=1 FETS_TRAINMODE=1 FETS_RETRAIN=1 \
  fets-credentia/target/release/fets-credentia export forecasts/final_v7.csv 2> forecasts/final_v7.log
.venv/bin/python -W ignore scripts/score.py forecasts/final_v7.csv final_v7 > results/final_v7_summary.txt 2>&1
.venv/bin/python -W ignore scripts/winloss.py results/scores_final_v7.parquet > results/final_v7_winloss.txt 2>&1
cp results/winloss_vs_chronos2.csv results/winloss_vs_chronos2_v7.csv
echo done
