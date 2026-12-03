"""Aggregate a run like the GIFT-Eval leaderboard: per configuration the
ratio to the seasonal naive, geometric mean over configurations.

Usage: summary.py runs/<name> [runs/<other> ...]
"""
import sys

import numpy as np
import polars as pl

for d in sys.argv[1:]:
    s = pl.read_csv(f"{d}/scores.csv")
    g = lambda c: float(np.exp(np.mean(np.log(s[c] / s[f"{c}_snaive"]))))
    print(f"{d}: {s.height} configs, MASE {g('MASE'):.4f}, CRPS {g('CRPS'):.4f} (geometric mean ratio to "
          f"seasonal naive), {s['seconds'].sum():.0f}s in credentia")
