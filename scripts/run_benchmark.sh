#!/usr/bin/env bash
# The benchmark through the credentia command line only (scripts/cli_run.py):
# all 30 exported series, the 35 FETS shifts, contexts 672 / 2,000 / 8,000,
# horizons 96 / 192 / 288; then scored with the FETS metrics and ranked
# against every published model. Binary: env CREDENTIA (default cli/bin/credentia).
set -e
cd "$(dirname "$0")/.."
JOBS=${JOBS:-16}
SERIES=$(ls export/*.csv | grep -v '\.\(weather\|nwp\|wxpts\|nwppts\)\.csv$' | xargs -n1 basename | sed 's/\.csv$//' | paste -sd,)
.venv/bin/python scripts/cli_run.py --series "$SERIES" --out forecasts/credentia.csv --jobs "$JOBS" \
  2> forecasts/credentia.log
.venv/bin/python -W ignore scripts/score.py forecasts/credentia.csv credentia > results/credentia_summary.txt 2>&1
.venv/bin/python -W ignore scripts/winloss.py results/scores_credentia.parquet > results/credentia_winloss.txt 2>&1
.venv/bin/python scripts/rank_tables.py results/scores_credentia.parquet > results/credentia_ranks.txt
echo done
