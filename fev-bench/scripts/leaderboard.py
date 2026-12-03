"""fev-bench leaderboard from the published results (fev GitHub,
benchmarks/fev_bench/results/*.csv), with credentia's test run added,
computed by the fev repo's own leaderboard code
(scripts/generate_fev_bench_figures.py: baseline Seasonal Naive, tasks a
model was trained on imputed with Chronos-Bolt, failed tasks with the
baseline, ranked by win rate).

Usage: leaderboard.py [runs/<name>/summaries.csv] [--metric SQL] [--out results/leaderboard_SQL.csv]
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent.parent
UP = HERE / "data" / "upstream"
spec = importlib.util.spec_from_file_location("fevfig", UP / "scripts" / "generate_fev_bench_figures.py")
fevfig = importlib.util.module_from_spec(spec)
sys.modules["fevfig"] = fevfig
spec.loader.exec_module(fevfig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("summaries", nargs="?")
    ap.add_argument("--metric", default="SQL")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    s = fevfig.load_summaries(UP / "benchmarks" / "fev_bench" / "results")
    if a.summaries:
        ours = pd.read_csv(a.summaries)
        ours["model_name"] = "credentia"
        s = pd.concat([s, ours[[c for c in ours.columns if c in s.columns]]], ignore_index=True)
    lb = fevfig.compute_leaderboard(s, a.metric)
    out = Path(a.out or HERE / "results" / f"leaderboard_{a.metric}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    lb.to_csv(out)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 200)
    print(lb)


if __name__ == "__main__":
    main()
