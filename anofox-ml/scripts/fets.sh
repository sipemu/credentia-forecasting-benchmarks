#!/usr/bin/env bash
# anofox-ml/scripts/fets.sh <iteration> "<what>" <fets_run.py args...>: one FETS run of the anofox_ml
# driver, wrapped by ledger/run.py (SPLIT=test for the evaluation run).
set -e
cd "$(dirname "$0")/../.."
it=$1; what=$2; shift 2
exec .venv/bin/python ledger/run.py fets "$it" "$what" -- \
  uv run -q --python .venv/bin/python --with duckdb==1.5.6 --no-project python anofox-ml/scripts/fets_run.py "$@"
