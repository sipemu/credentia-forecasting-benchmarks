"""GIFT-Eval v3 search aggregate: per candidate (and post-processing variant) the geometric mean
over configurations of CRPS and MASE relative to the seasonal naive on the validation windows,
overall and per frequency group, and per fold of the windows (i mod 3) to check stability.

  gift_v3_eval.py ../gift-eval/runs/v3r1/results.csv [more results.csv ...] [--group]
"""
import json
import sys

import numpy as np
import pandas as pd

GROUPS = {"S": "sub-hourly", "T": "sub-hourly", "H": "hourly", "D": "daily", "W": "weekly-monthly",
          "M": "weekly-monthly", "Q": "quarterly-yearly", "A": "quarterly-yearly"}


def group(cfg: str) -> str:
    f = cfg.split("/")[1].lstrip("0123456789").upper()[:1]
    return GROUPS.get(f, "other")


def load(paths) -> pd.DataFrame:
    d = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True).drop_duplicates(["config", "candidate"], keep="last")
    d["group"] = d["config"].map(group)
    d["rc"] = d["CRPS"] / d["CRPS_snaive"]
    d["rm"] = d["MASE"] / d["MASE_snaive"]
    for f in range(3):
        d[f"rc{f}"] = [json.loads(a)[f] / json.loads(b)[f] if isinstance(a, str) else np.nan
                       for a, b in zip(d["CRPS_folds"], d["CRPS_snaive_folds"])]
    return d


def table(d: pd.DataFrame, by_group: bool = False) -> pd.DataFrame:
    g = lambda v: float(np.exp(np.log(v[np.isfinite(v) & (v > 0)]).mean()))  # noqa: E731
    keys = ["group", "candidate"] if by_group else ["candidate"]
    full = d.groupby("candidate")["config"].nunique()
    d = d[d["candidate"].map(full) == full.max()]
    t = d.groupby(keys).agg(CRPS=("rc", g), MASE=("rm", g), f0=("rc0", g), f1=("rc1", g), f2=("rc2", g),
                            configs=("config", "nunique")).round(4)
    return t.sort_values(keys[:-1] + ["CRPS"])


if __name__ == "__main__":
    paths = [a for a in sys.argv[1:] if not a.startswith("--")]
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 400)
    print(table(load(paths), "--group" in sys.argv).to_string())
