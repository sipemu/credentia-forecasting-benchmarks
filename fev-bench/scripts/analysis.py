"""Where credentia stands per task: its rank by SQL among the published models
(those with results on at least 95 tasks), its SQL relative to Chronos-2's and
the seasonal naive's, by covariates, BART choice, multivariate target,
seasonality and panel size.

Usage: analysis.py runs/test/summaries.csv  -> results/ranks_by_task.csv, printed groups
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.argv = sys.argv[:2]
import leaderboard as L  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
s = L.fevfig.load_summaries(L.UP / "benchmarks" / "fev_bench" / "results")
me = pd.read_csv(sys.argv[1]).set_index("task_name")
p = s.pivot_table(index="task_name", columns="model_name", values="SQL")
p["credentia"] = me.SQL
p = p.dropna(axis=1, thresh=95)
ch = json.load(open(HERE / "runs" / "validation_choices.json"))
t = pd.DataFrame({"rank": p.rank(axis=1, method="min")["credentia"], "models": p.notna().sum(axis=1),
                  "vs_Chronos2": p["credentia"] / p["Chronos-2"], "vs_naive": p["credentia"] / p["Seasonal Naive"]})
t["bart"] = [ch[x]["bart"] for x in t.index]
t["covariates"] = [bool(json.loads(me.loc[x, "known_dynamic_columns"] or "[]")) for x in t.index]
t["multivariate"] = [str(me.loc[x, "target"]).startswith("[") for x in t.index]
t["seasonality"] = me.seasonality
t["series"] = me.num_forecasts / me.num_windows
t.sort_values("rank").to_csv(HERE / "results" / "ranks_by_task.csv")
geo = lambda x: float(np.exp(np.log(x).mean()))  # noqa: E731
t["season_group"] = pd.cut(t.seasonality, [0, 1, 7, 12, 24, 100, 10**4],
                           labels=["1", "2-7", "8-12", "13-24", "25-100", ">100"])
t["panel"] = pd.qcut(t.series, 3, labels=["few series", "mid", "many series"])
for k in ["covariates", "bart", "multivariate", "season_group", "panel"]:
    print(t.groupby(k, observed=True).agg(tasks=("rank", "size"), median_rank=("rank", "median"),
                                          geo_vs_Chronos2=("vs_Chronos2", geo),
                                          beats_Chronos2=("vs_Chronos2", lambda x: int((x < 1).sum()))).round(3))
