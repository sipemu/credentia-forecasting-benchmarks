"""Aggregate a validation search: per candidate feature set, the geometric mean over tasks
(configurations) of the error relative to the seasonal naive on the same windows.

fev-bench: SQL / SQL_snaive, or WQL / WQL_snaive for tasks where SQL is undefined on the
validation windows (as credentia's run_bss.py); GIFT-Eval: CRPS and MASE / the naive's.
Only tasks with a finite value for every listed candidate count.

  search.py fev ../fev-bench/runs/s1/results.csv
  search.py gift ../gift-eval/runs/s1/results.csv
  search.py fets ../fets/runs/s1/results.csv   (NRMSE / naive per window; gmean_mase is nCRPS)
"""
import sys

import numpy as np
import pandas as pd


def table(bench: str, path: str) -> pd.DataFrame:
    d = pd.read_csv(path)
    d = d[d["candidate"].notna()]
    if bench == "fev":
        sql_ok = d.groupby("task_name")["SQL"].transform(lambda v: np.isfinite(v).all())
        d["ratio"] = np.where(sql_ok, d["SQL"] / d["SQL_snaive"], d["WQL"] / d["WQL_snaive"])
        d["ratio_mase"] = d["MASE"] / d["MASE_snaive"]
        key = "task_name"
    elif bench == "fets":  # per window NRMSE / seasonal naive's, the 28 scored series
        import json
        from pathlib import Path
        man = json.load(open(Path(__file__).resolve().parents[2] / "fets" / "prepared" / "manifest.json"))
        scored = {m["id"] for m in man if m.get("upstream_dataset")}
        d = d[d["series"].isin(scored)].copy()
        d["ratio"] = d["NRMSE"] / d["snaive_NRMSE"]
        d["ratio_mase"] = d["nCRPS"]
        d["config"] = d["series"] + "|" + d["context_length"].astype(str) + "|" + d["horizon"].astype(str) + "|" + d["shift"].astype(str)
        key = "config"
    else:
        d["ratio"] = d["CRPS"] / d["CRPS_snaive"]
        d["ratio_mase"] = d["MASE"] / d["MASE_snaive"]
        key = "config"
    w = d.pivot_table(index=key, columns="candidate", values="ratio")
    wm = d.pivot_table(index=key, columns="candidate", values="ratio_mase")
    ok = np.isfinite(w).all(axis=1) & (w > 0).all(axis=1)
    out = pd.DataFrame({"gmean": np.exp(np.log(w[ok]).mean()), "gmean_mase": np.exp(np.log(wm[ok].clip(lower=1e-9)).mean()),
                        "tasks": ok.sum()})
    return out.sort_values("gmean")


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    print(table(sys.argv[1], sys.argv[2]).to_string())
