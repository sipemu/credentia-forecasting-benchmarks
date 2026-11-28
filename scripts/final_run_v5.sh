#!/usr/bin/env bash
# Frozen model v5 = credentia training mode (dev split round 7, variant T):
# v4 with BART fitted once per series on up to a year of history that ends
# before the context of the earliest validation window; the state space
# per window on its residuals. Compare against upstream's training-mode
# baselines (XGBoost, random forest, fine-tuned Chronos-2) as well.
set -e
cd "$(dirname "$0")/.."
RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-8} FETS_MODEL=ar FETS_TRANSFORMS=none,log FETS_WEATHER=const FETS_BART=1 FETS_CALIBRATE=1 \
  FETS_PHI=0.9,0.95,0.98,0.995 FETS_HETERO=select FETS_WXINTERP=1 FETS_TRAINMODE=1 \
  fets-credentia/target/release/fets-credentia export forecasts/final_v5.csv 2> forecasts/final_v5.log
.venv/bin/python -W ignore scripts/score.py forecasts/final_v5.csv final_v5 > results/final_v5_summary.txt 2>&1
.venv/bin/python -W ignore scripts/winloss.py results/scores_final_v5.parquet > results/final_v5_winloss.txt 2>&1
cp results/winloss_vs_chronos2.csv results/winloss_vs_chronos2_v5.csv
echo done
