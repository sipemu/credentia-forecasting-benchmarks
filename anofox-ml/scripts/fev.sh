#!/usr/bin/env bash
# anofox-ml/scripts/fev.sh <iteration> "<what>" <fev_run.py args...>: one fev-bench run of the
# anofox_ml driver, wrapped by ledger/run.py (SPLIT=test for the test run).
set -e
cd "$(dirname "$0")/../.."
it=$1; what=$2; shift 2
exec .venv/bin/python ledger/run.py fev-bench "$it" "$what" -- \
  uv run -q --python .venv-fev/bin/python --with duckdb==1.5.6 --no-project python anofox-ml/scripts/fev_run.py "$@"
