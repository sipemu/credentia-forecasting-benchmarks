"""anofox_ml next to credentia and the published models on fev-bench, per task and by group.

Per task: anofox_ml's rank by SQL among the published models with at least 95 tasks plus
credentia, its SQL relative to credentia's, Chronos-2's and the seasonal naive's; groups by known
covariates, multivariate target, seasonality; the leaderboard on the 30 covariate tasks.

Usage (fev venv): fev_compare.py -> ../fev-bench/ranks_by_task.csv, ../fev-bench/leaderboard_SQL_covariate_tasks.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
REPO = HERE.parent
sys.argv = sys.argv[:1]
sys.path.insert(0, str(REPO / "fev-bench" / "scripts"))
import leaderboard as L  # noqa: E402
from fev.analysis import TASK_DEF_COLUMNS  # noqa: E402

s = L.fevfig.load_summaries(L.UP / "benchmarks" / "fev_bench" / "results")
own = {"anofox_ml": HERE / "fev-bench" / "test_summaries.csv", "credentia": REPO / "fev-bench" / "runs" / "test" / "summaries.csv"}
frames = {}
for name, path in own.items():
    d = pd.read_csv(path)
    d["model_name"] = name
    for c in TASK_DEF_COLUMNS:
        if c in d and not pd.api.types.is_numeric_dtype(d[c]):
            d[c] = d[c].map(lambda v: str(json.loads(v)) if isinstance(v, str) and v[:1] in "[{" else v)
    frames[name] = d
me = frames["anofox_ml"].set_index("task_name")
p = s.pivot_table(index="task_name", columns="model_name", values="SQL")
p = p.dropna(axis=1, thresh=95)
for name, d in frames.items():
    p[name] = d.set_index("task_name").SQL
t = pd.DataFrame({"rank": p.rank(axis=1, method="min")["anofox_ml"], "models": p.notna().sum(axis=1),
                  "vs_credentia": p["anofox_ml"] / p["credentia"], "vs_Chronos2": p["anofox_ml"] / p["Chronos-2"],
                  "vs_naive": p["anofox_ml"] / p["Seasonal Naive"],
                  "credentia_vs_naive": p["credentia"] / p["Seasonal Naive"]})
t["covariates"] = [me.loc[x, "known_dynamic_columns"] not in ("[]", None) and isinstance(me.loc[x, "known_dynamic_columns"], str)
                   and me.loc[x, "known_dynamic_columns"] != "[]" for x in t.index]
t["multivariate"] = [str(me.loc[x, "target"]).startswith("[") for x in t.index]
t["seasonality"] = me.seasonality
t["series"] = me.num_forecasts / me.num_windows
t.sort_values("rank").round(4).to_csv(HERE / "fev-bench" / "ranks_by_task.csv")
geo = lambda x: float(np.exp(np.log(x).mean()))  # noqa: E731
t["season_group"] = pd.cut(t.seasonality, [0, 1, 7, 24, 10**4], labels=["1", "2-7", "8-24", ">24"])
pd.set_option("display.width", 200)
print("all:", len(t), "tasks; geo vs naive", round(geo(t.vs_naive), 3),
      "credentia", round(geo(t.credentia_vs_naive), 3), "; vs credentia", round(geo(t.vs_credentia), 3),
      "; vs Chronos-2", round(geo(t.vs_Chronos2), 3), "; beats credentia on", int((t.vs_credentia < 1).sum()))
for k in ["covariates", "multivariate", "season_group"]:
    print(t.groupby(k, observed=True).agg(tasks=("rank", "size"), median_rank=("rank", "median"),
                                          geo_vs_naive=("vs_naive", geo), credentia_vs_naive=("credentia_vs_naive", geo),
                                          geo_vs_credentia=("vs_credentia", geo), geo_vs_Chronos2=("vs_Chronos2", geo),
                                          beats_credentia=("vs_credentia", lambda x: int((x < 1).sum()))).round(3).to_string())
cov_tasks = set(t.index[t.covariates])
allsum = pd.concat([s] + [d[[c for c in d.columns if c in s.columns]] for d in frames.values()], ignore_index=True)
lb = L.fevfig.compute_leaderboard(allsum[allsum.task_name.isin(cov_tasks)], "SQL")
lb.to_csv(HERE / "fev-bench" / "leaderboard_SQL_covariate_tasks.csv")
lb = lb.reset_index(drop=True)
print("covariate tasks:", len(cov_tasks))
print(lb[lb.model_name.isin(["anofox_ml", "credentia", "Chronos-2", "TabPFN-TS", "Stat. Ensemble"])][["model_name", "win_rate", "skill_score"]])
