"""Pick the model that backtests best, refit on all data, and forecast."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .backtest import ModelScore, compare, factories
from .data import FREQS


@dataclass
class ForecastResult:
    chosen: str
    scores: list[ModelScore]
    baseline: str
    improvement_vs_baseline_pct: float | None
    table: pd.DataFrame  # period, forecast, lower, upper

    def to_dict(self) -> dict:
        return {
            "chosen_model": self.chosen,
            "baseline_model": self.baseline,
            "improvement_vs_baseline_pct": self.improvement_vs_baseline_pct,
            "backtest": [s.row() for s in self.scores],
            "forecast": [
                {
                    "period": r.period.strftime("%Y-%m-%d"),
                    "forecast": round(float(r.forecast), 2),
                    "lower": round(float(r.lower), 2),
                    "upper": round(float(r.upper), 2),
                }
                for r in self.table.itertuples()
            ],
        }


def auto_forecast(
    series: pd.Series,
    freq: str,
    horizon: int,
    m: int,
    folds: int = 3,
    level: float = 0.9,
) -> ForecastResult:
    y = series.to_numpy(dtype=float)
    scores = compare(y, horizon, folds, m)
    best = scores[0]
    names = [s.model for s in scores]
    baseline = "seasonal_naive" if "seasonal_naive" in names else "naive"
    base = next(s for s in scores if s.model == baseline)
    improvement = None
    if base.mae > 0:
        improvement = round((base.mae - best.mae) / base.mae * 100, 1)
    model = None
    for fac in factories(m, len(y)):
        cand = fac()
        if cand.name == best.model:
            model = cand.fit(y)
            break
    if model is None:  # pragma: no cover - names always line up
        raise RuntimeError(f"could not rebuild {best.model}")
    mean = model.predict(horizon)
    lo, hi = model.interval(horizon, level)
    future = pd.date_range(series.index[-1], periods=horizon + 1, freq=FREQS[freq])[1:]
    table = pd.DataFrame({"period": future, "forecast": mean, "lower": lo, "upper": hi})
    return ForecastResult(best.model, scores, baseline, improvement, table)


def forecast_many(groups: dict[str, pd.Series], freq: str, horizon: int, m: int, folds: int = 3) -> dict:
    out = {}
    for key, s in groups.items():
        try:
            out[key] = auto_forecast(s, freq, horizon, m, folds).to_dict()
        except ValueError as exc:
            out[key] = {"error": str(exc)}
    return out


def total(result: ForecastResult) -> float:
    return float(np.sum(result.table["forecast"]))
