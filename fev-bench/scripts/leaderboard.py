"""fev-bench leaderboard from the published results (fev GitHub,
benchmarks/fev_bench/results/*.csv), with credentia's test run added,
computed by the fev repo's own leaderboard code
(scripts/generate_fev_bench_figures.py: baseline Seasonal Naive, tasks a
model was trained on imputed with Chronos-Bolt, failed tasks with the
baseline, ranked by win rate).

Usage: leaderboard.py [runs/<name>/summaries.csv] [--extra name=path ...] [--metric SQL] [--out results/leaderboard_SQL.csv]
(--extra: more own models, e.g. anofox_ml=../anofox-ml/fev-bench/runs/test/results.csv; fev summaries)
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
from fev.analysis import TASK_DEF_COLUMNS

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
    ap.add_argument("--extra", action="append", default=[], help="name=path of another own model's summaries")
    a = ap.parse_args()
    s = fevfig.load_summaries(UP / "benchmarks" / "fev_bench" / "results")
    own = ([("credentia", a.summaries)] if a.summaries else []) + [tuple(e.split("=", 1)) for e in a.extra]
    for name, path in own:
        ours = pd.read_csv(path)
        ours["model_name"] = name
        # run.py saves list-valued task fields as JSON; the published summaries
        # use Python's repr, and fev matches tasks on these strings.
        for c in TASK_DEF_COLUMNS:
            if c in ours and not pd.api.types.is_numeric_dtype(ours[c]):
                ours[c] = ours[c].map(lambda v: str(json.loads(v)) if isinstance(v, str) and v[:1] in "[{" else v)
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
