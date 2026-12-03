"""GIFT-Eval windows and scoring, exactly as the official notebooks (gift-eval
notebooks/naive.ipynb): the 97 configurations, multivariate series split into
univariate ones, 9 quantiles, gluonts' evaluate_forecasts with MASE and the
mean weighted quantile loss (the leaderboard's CRPS).

Two splits:
  test        Dataset.test_data: the official windows (forecast once, at the end)
  validation  the same construction on the series cut before the first test
              window: the last VAL_WINDOWS windows of h steps before the test
              region. No test value is ever read for validation.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import logging
import warnings

import numpy as np
from gluonts.dataset.split import split
from gluonts.ev.metrics import MASE, ND, MSE, MeanWeightedSumQuantileLoss
from gluonts.model.evaluation import evaluate_forecasts
from gluonts.model.forecast import QuantileForecast
from gluonts.time_feature import get_seasonality

HERE = Path(__file__).resolve().parent.parent
os.environ.setdefault("GIFT_EVAL", str(HERE / "data" / "gifteval"))
from gift_eval.data import Dataset  # noqa: E402

warnings.filterwarnings("ignore")
logging.getLogger("gluonts").setLevel(logging.ERROR)

QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
VAL_WINDOWS = 5

SHORT = ("m4_yearly m4_quarterly m4_monthly m4_weekly m4_daily m4_hourly electricity/15T electricity/H "
         "electricity/D electricity/W solar/10T solar/H solar/D solar/W hospital covid_deaths us_births/D "
         "us_births/M us_births/W saugeenday/D saugeenday/M saugeenday/W temperature_rain_with_missing "
         "kdd_cup_2018_with_missing/H kdd_cup_2018_with_missing/D car_parts_with_missing restaurant "
         "hierarchical_sales/D hierarchical_sales/W LOOP_SEATTLE/5T LOOP_SEATTLE/H LOOP_SEATTLE/D SZ_TAXI/15T "
         "SZ_TAXI/H M_DENSE/H M_DENSE/D ett1/15T ett1/H ett1/D ett1/W ett2/15T ett2/H ett2/D ett2/W "
         "jena_weather/10T jena_weather/H jena_weather/D bitbrains_fast_storage/5T bitbrains_fast_storage/H "
         "bitbrains_rnd/5T bitbrains_rnd/H bizitobs_application bizitobs_service bizitobs_l2c/5T "
         "bizitobs_l2c/H").split()
MED_LONG = ("electricity/15T electricity/H solar/10T solar/H kdd_cup_2018_with_missing/H LOOP_SEATTLE/5T "
            "LOOP_SEATTLE/H SZ_TAXI/15T M_DENSE/H ett1/15T ett1/H ett2/15T ett2/H jena_weather/10T "
            "jena_weather/H bitbrains_fast_storage/5T bitbrains_rnd/5T bizitobs_application bizitobs_service "
            "bizitobs_l2c/5T bizitobs_l2c/H").split()
PRETTY = {"saugeenday": "saugeen", "temperature_rain_with_missing": "temperature_rain",
          "kdd_cup_2018_with_missing": "kdd_cup_2018", "car_parts_with_missing": "car_parts"}
PROPS = json.load(open(HERE / "data" / "upstream" / "notebooks" / "dataset_properties.json"))


def configs() -> list[tuple[str, str, str]]:
    """(dataset name, term, leaderboard key 'key/freq/term'), the 97 configurations."""
    out = []
    for name in SHORT:
        for term in ("short", "medium", "long"):
            if term != "short" and name not in MED_LONG:
                continue
            if "/" in name:
                key, freq = name.split("/")
                key = PRETTY.get(key.lower(), key.lower())
            else:
                key = PRETTY.get(name.lower(), name.lower())
                freq = PROPS[key]["frequency"]
            out.append((name, term, f"{key}/{freq}/{term}"))
    return out


class Config:
    def __init__(self, name: str, term: str, split_: str):
        uni = Dataset(name=name, term=term, to_univariate=False).target_dim != 1
        self.ds = Dataset(name=name, term=term, to_univariate=uni)
        self.h = self.ds.prediction_length
        self.freq = self.ds.freq
        self.season = get_seasonality(self.freq)
        self.split = split_
        if split_ == "test":
            self.data = self.ds.test_data
            self.windows = self.ds.windows
        else:
            w = self.ds.windows
            base = [dict(e, target=e["target"][..., : e["target"].shape[-1] - self.h * w])
                    for e in self.ds.gluonts_dataset]
            self.windows = min(w, VAL_WINDOWS)
            _, tmpl = split(base, offset=-self.h * self.windows)
            self.data = tmpl.generate_instances(prediction_length=self.h, windows=self.windows, distance=self.h)

    def select(self, sample: int | None, seed: int = 0):
        """Keep a fixed random sample of at most `sample` windows (development only)."""
        self.pairs = list(self.data)
        if sample and len(self.pairs) > sample:
            idx = np.sort(np.random.default_rng(seed).choice(len(self.pairs), sample, replace=False))
            self.pairs = [self.pairs[i] for i in idx]
        return self

    def contexts(self, max_context: int | None = None):
        """(window index, item_id, context values) per selected window."""
        if not hasattr(self, "pairs"):
            self.select(None)
        for i, (inp, _) in enumerate(self.pairs):
            y = np.asarray(inp["target"], dtype=float)
            if max_context:
                y = y[-max_context:]
            yield i, inp["item_id"], y

    def score(self, quantiles: np.ndarray, mean: np.ndarray | None = None) -> dict:
        """quantiles: (windows, 9, h) in contexts() order -> the leaderboard's metrics."""
        fcs = []
        for (inp, _), q, m in zip(self.pairs, quantiles, mean if mean is not None else [None] * len(quantiles)):
            arr, keys = q, [str(p) for p in QUANTILES]
            if m is not None:
                arr, keys = np.vstack([q, m[None]]), keys + ["mean"]
            fcs.append(QuantileForecast(arr, start_date=inp["start"] + inp["target"].shape[-1],
                                        forecast_keys=keys, item_id=inp.get("item_id")))
        td = _Pairs([a for a, _ in self.pairs], [b for _, b in self.pairs])
        res = evaluate_forecasts(
            fcs, test_data=td,
            metrics=[MSE(forecast_type="mean"), MASE(), ND(), MeanWeightedSumQuantileLoss(quantile_levels=QUANTILES)],
            axis=None, mask_invalid_label=True, allow_nan_forecast=False, seasonality=self.season)
        return {"MASE": float(res["MASE[0.5]"].iloc[0]), "CRPS": float(res["mean_weighted_sum_quantile_loss"].iloc[0]),
                "ND": float(res["ND[0.5]"].iloc[0])}


class _Pairs:
    def __init__(self, input, label):
        self.input, self.label = input, label


def seasonal_naive_quantiles(cfg: Config) -> np.ndarray:
    """A check of the scoring: the seasonal naive's point forecast at every quantile."""
    out = []
    for _, _, y in cfg.contexts():
        y = y[np.isfinite(y)] if np.isfinite(y).any() else np.zeros(1)
        s = cfg.season if len(y) >= cfg.season else 1
        last = y[-s:]
        f = np.tile(last, math.ceil(cfg.h / s))[: cfg.h]
        out.append(np.repeat(f[None], len(QUANTILES), 0))
    return np.array(out)
