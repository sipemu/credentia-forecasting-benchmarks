"""Run one development (or test) command and append its cost to ledger/runs.csv:
wall time and the CPU time of the command and all its children.

Usage: run.py <benchmark> <iteration> "<what>" -- <command ...>
"""
import csv
import datetime as dt
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

LEDGER = Path(__file__).resolve().parent / "runs.csv"
COLS = ["start_utc", "benchmark", "iteration", "what", "split", "wall_s", "cpu_user_s", "cpu_sys_s", "exit"]


def main():
    i = sys.argv.index("--")
    bench, it, what = sys.argv[1:i]
    cmd = sys.argv[i + 1:]
    split = os.environ.get("SPLIT", "validation")
    start = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.time()
    code = subprocess.call(cmd)
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    row = dict(start_utc=start, benchmark=bench, iteration=it, what=what, split=split,
               wall_s=round(time.time() - t0, 1), cpu_user_s=round(r1.ru_utime - r0.ru_utime, 1),
               cpu_sys_s=round(r1.ru_stime - r0.ru_stime, 1), exit=code)
    new = not LEDGER.exists()
    with open(LEDGER, "a", newline="") as f:
        w = csv.DictWriter(f, COLS)
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"[ledger] {bench} #{it} {what}: wall {row['wall_s']}s, cpu {row['cpu_user_s'] + row['cpu_sys_s']:.0f}s",
          file=sys.stderr)
    sys.exit(code)


if __name__ == "__main__":
    main()
