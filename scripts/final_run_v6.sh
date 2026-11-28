#!/usr/bin/env bash
# Frozen model v6 (dev split round 8, variant S6): v5, with the BART source
# (window BART as v4, trained BART as v5) picked per (series, context) on 6
# validation windows; the training history ends before them.
set -e
cd "$(dirname "$0")/.."
RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-8} FETS_MODEL=ar FETS_TRANSFORMS=none,log FETS_WEATHER=const FETS_BART=1 FETS_CALIBRATE=1 \
  FETS_PHI=0.9,0.95,0.98,0.995 FETS_HETERO=select FETS_WXINTERP=1 FETS_TRAINMODE=1 FETS_BARTSRC=select FETS_VAL=6 \
  fets-credentia/target/release/fets-credentia export forecasts/final_v6.csv 2> forecasts/final_v6.log
.venv/bin/python -W ignore scripts/score.py forecasts/final_v6.csv final_v6 > results/final_v6_summary.txt 2>&1
.venv/bin/python -W ignore scripts/winloss.py results/scores_final_v6.parquet > results/final_v6_winloss.txt 2>&1
cp results/winloss_vs_chronos2.csv results/winloss_vs_chronos2_v6.csv
echo done
