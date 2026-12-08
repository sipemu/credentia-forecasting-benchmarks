#!/usr/bin/env bash
# anofox-ml/scripts/gift.sh <iteration> "<what>" <gift_run.py args...>: one GIFT-Eval run of the
# anofox_ml driver, wrapped by ledger/run.py (SPLIT=test for the test run).
set -e
cd "$(dirname "$0")/../.."
it=$1; what=$2; shift 2
exec .venv/bin/python ledger/run.py gift-eval "$it" "$what" -- \
  uv run -q --python .venv-gift/bin/python --with duckdb==1.5.6 --no-project python anofox-ml/scripts/gift_run.py "$@"
