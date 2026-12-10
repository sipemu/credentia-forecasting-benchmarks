"""GIFT-Eval v3, rounds 3-5 as one chain: each round's candidates are run on the validation windows
(gift.sh, 90 windows per configuration), evaluated (gift_v3_eval.py), and the winner, the lowest
CRPS / naive that also beats the round's incumbent in at least 2 of the 3 folds, becomes the next
round's base. Separately for the sub-hourly configurations and the rest. Decisions are appended
to ../gift-eval/v3_search_log.json.

  round 3  combinations of round 2's improvements
  round 4  hyperparameters on the round-3 winner
  round 5  training rows: 400,000 + 100,000 (vs 150,000 + 50,000)
Every candidate carries post-processing variants (width factor, blends) for the calibration
choice made after the chain.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
import gift_v3_eval as E  # noqa: E402

GD = HERE.parent / "gift-eval"
LOG = GD / "v3_search_log.json"
POST = [[1.0, 0.8], [1.0, 0.9], [1.0, 1.1], [0.9, 1.0], [0.75, 1.0]]
G = ["base", "lags", "roll", "seas", "trend", "cal", "tsf", "x2"]
HP = {"hp_small": {"learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 50, "colsample_bytree": 0.8},
      "hp_big": {"learning_rate": 0.05, "num_leaves": 127, "min_child_samples": 20},
      "hp_reg": {"learning_rate": 0.05, "num_leaves": 63, "min_child_samples": 100, "colsample_bytree": 0.6,
                 "reg_lambda": 1.0}}


def run(name: str, part: str, cands: list, it: str, rows=(150_000, 50_000)) -> pd.DataFrame:
    cfgs = json.load(open(GD / "v3_config_groups.json"))[part]
    for c in cands:
        c["opt"] = {**c.get("opt", {}), "post": POST}
    env = {**os.environ, "ANOFOX_R_MAIN": str(rows[0]), "ANOFOX_R_CAL": str(rows[1])}
    what = f"anofox_ml v3 GIFT {name} ({part}): " + ", ".join(c["name"] for c in cands)
    with open(GD / f"v3_{name}_{part}.log", "w") as log:
        subprocess.call([str(HERE / "gift.sh"), it, what, "--split", "validation", "--name", f"v3{name}", "--sample", "90",
                         "--configs", ",".join(cfgs), "--workers", "4", "--threads", "4", "--candidates", json.dumps(cands)],
                        stdout=log, stderr=subprocess.STDOUT)
    d = E.load([GD / "runs" / f"v3{name}" / "results.csv"])
    return E.table(d[d["config"].isin(cfgs) & d["candidate"].isin([c["name"] for c in cands])])


def pick(t: pd.DataFrame, incumbent: str) -> str:
    best = t.index[0]
    if best == incumbent:
        return incumbent
    wins = sum(t.loc[best, f"f{f}"] < t.loc[incumbent, f"f{f}"] for f in range(3))
    return best if wins >= 2 else incumbent


def log(entry: dict):
    hist = json.loads(LOG.read_text()) if LOG.exists() else []
    hist.append(entry)
    LOG.write_text(json.dumps(hist, indent=1))


def main():
    base = {"rest": {"groups": G, "opt": {"target": "snaive", "objective": "l1", "qobj": True}},
            "sub": {"groups": G + ["x3"], "opt": {}}}
    combos = {"rest": [("r3_ref", G, {}), ("r3_tsfa", G + ["tsfa"], {}), ("r3_tsfa_x3", G + ["tsfa", "x3"], {}),
                       ("r3_tsfa_x3_slim", [g for g in G if g not in ("roll", "x2")] + ["tsfa", "x3"], {})],
              "sub": [("r3_ref", G + ["x3"], {}), ("r3_nox2", [g for g in G if g != "x2"] + ["x3"], {}),
                      ("r3_slim", [g for g in G if g not in ("roll", "x2")] + ["x3"], {})]}
    for part in ("rest", "sub"):
        b = base[part]
        cands = [{"name": n, "groups": g, "opt": dict(b["opt"])} for n, g, _ in combos[part]]
        t = run("r3", part, cands, "v3-3")
        w = pick(t, "r3_ref")
        log({"round": 3, "part": part, "table": t.reset_index().to_dict("records"), "winner": w})
        best = next(c for c in cands if c["name"] == w)
        cands = [{"name": "r4_ref", "groups": best["groups"], "opt": dict(best["opt"])}]
        cands += [{"name": f"r4_{k}", "groups": best["groups"], "opt": {**best["opt"], "params": v, "max_trees": 1000}}
                  for k, v in HP.items()]
        t = run("r4", part, cands, "v3-4")
        w = pick(t, "r4_ref")
        log({"round": 4, "part": part, "table": t.reset_index().to_dict("records"), "winner": w})
        best = next(c for c in cands if c["name"] == w)
        cands = [{"name": "r5_rows400k", "groups": best["groups"], "opt": dict(best["opt"])}]
        t5 = run("r5", part, cands, "v3-5", rows=(400_000, 100_000))
        t4 = t.loc[[w]].rename(index={w: "r5_rows150k"})
        t = pd.concat([t5, t4]).sort_values("CRPS")
        w = pick(t, "r5_rows150k")
        log({"round": 5, "part": part, "table": t.reset_index().to_dict("records"), "winner": w,
             "candidate": {**best, "rows": [400_000, 100_000] if w == "r5_rows400k" else [150_000, 50_000],
                           "from": f"v3r4/{best['name']}" if w != "r5_rows400k" else "v3r5/r5_rows400k"}})
    (GD / "v3_search.done").write_text("done\n")


if __name__ == "__main__":
    main()
