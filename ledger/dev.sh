#!/usr/bin/env bash
# ledger/dev.sh <benchmark> <iteration> "<what>" <driver args...>: one wrapped development run
# (validation split) of gift-eval or fev-bench (driver: env DRIVER, default run.py);
# its wall and CPU time go to ledger/runs.csv.
set -e
cd "$(dirname "$0")/.."
b=$1; it=$2; what=$3; shift 3
case $b in
  gift-eval) py=.venv-gift/bin/python ;;
  fev-bench) py=.venv-fev/bin/python ;;
esac
exec .venv/bin/python ledger/run.py "$b" "$it" "$what" -- $py "$b/scripts/${DRIVER:-run.py}" --split validation "$@"
