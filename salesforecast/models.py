"""Forecasting models behind one small interface.

Every model has fit(y) and predict(h). Prediction intervals come from the
model's in-sample one-step residuals, widened with the square root of the
horizon. That is a simple, documented approximation, not a full simulation.
"""
from __future__ import annotations

import math
import warnings

import numpy as np

Z = {0.8: 1.2816, 0.9: 1.6449, 0.95: 1.9600}


class Model:
    name = "model"

    def __init__(self) -> None:
        self._y: np.ndarray | None = None
        self._resid_sd = 0.0

    def fit(self, y) -> "Model":
        y = np.asarray(y, dtype=float)
        if y.ndim != 1 or len(y) < self.min_length():
            raise ValueError(f"{self.name} needs at least {self.min_length()} points")
        self._y = y
        self._fit(y)
        return self

    def min_length(self) -> int:
        return 2

    def _fit(self, y: np.ndarray) -> None:
        fitted = self._insample(y)
        resid = (y - fitted)[~np.isnan(fitted)]
        self._resid_sd = float(np.std(resid, ddof=1)) if len(resid) > 1 else 0.0

    def _insample(self, y: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict(self, h: int) -> np.ndarray:
        raise NotImplementedError

    def interval(self, h: int, level: float = 0.9) -> tuple[np.ndarray, np.ndarray]:
        if level not in Z:
            raise ValueError(f"level must be one of {sorted(Z)}")
        mean = self.predict(h)
        width = Z[level] * self._resid_sd * np.sqrt(np.arange(1, h + 1))
        return np.clip(mean - width, 0, None), mean + width


class Naive(Model):
    """Next value equals the last value."""

    name = "naive"

    def _insample(self, y):
        return np.concatenate([[np.nan], y[:-1]])

    def predict(self, h):
        return np.repeat(self._y[-1], h)


class SeasonalNaive(Model):
    """Next value equals the value one season ago."""

    name = "seasonal_naive"

    def __init__(self, m: int) -> None:
        super().__init__()
        self.m = m

    def min_length(self):
        return self.m + 1

    def _insample(self, y):
        return np.concatenate([np.full(self.m, np.nan), y[: -self.m]])

    def predict(self, h):
        last = self._y[-self.m:]
        return np.array([last[i % self.m] for i in range(h)])


class MovingAverage(Model):
    """Flat forecast at the mean of the last k values."""

    def __init__(self, k: int = 4) -> None:
        super().__init__()
        self.k = k
        self.name = f"moving_average_{k}"

    def min_length(self):
        return self.k + 1

    def _insample(self, y):
        out = np.full(len(y), np.nan)
        for i in range(self.k, len(y)):
            out[i] = y[i - self.k: i].mean()
        return out

    def predict(self, h):
        return np.repeat(self._y[-self.k:].mean(), h)


class ETS(Model):
    """Holt-Winters exponential smoothing (statsmodels), damped additive trend.

    Seasonality is used only when there are at least two full seasons;
    otherwise it falls back to a trend-only model.
    """

    def __init__(self, m: int, seasonal: bool = True) -> None:
        super().__init__()
        self.m = m
        self.seasonal = seasonal
        self.name = "ets_seasonal" if seasonal else "ets_trend"
        self._res = None

    def min_length(self):
        return 2 * self.m + 2 if self.seasonal else 6

    def _fit(self, y):
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ExponentialSmoothing(
                y,
                trend="add",
                damped_trend=True,
                seasonal="add" if self.seasonal else None,
                seasonal_periods=self.m if self.seasonal else None,
                initialization_method="estimated",
            )
            self._res = model.fit(optimized=True)
        resid = y - self._res.fittedvalues
        self._resid_sd = float(np.std(resid, ddof=1))

    def predict(self, h):
        return np.clip(np.asarray(self._res.forecast(h), dtype=float), 0, None)


def candidates(m: int, n: int) -> list[Model]:
    """Models that can be fitted on a training window of length n."""
    pool: list[Model] = [Naive(), MovingAverage(4), ETS(m, seasonal=False)]
    if n > m:
        pool.insert(1, SeasonalNaive(m))
    if n >= 2 * m + 2:
        pool.append(ETS(m, seasonal=True))
    return [p for p in pool if n >= p.min_length()]


def nan_safe(x: float) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else x
