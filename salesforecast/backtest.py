"""Rolling-origin backtests and error metrics."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .models import Model, SeasonalNaive, candidates


def mae(y, f) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(f))))


def rmse(y, f) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(f)) ** 2)))


def mape(y, f) -> float | None:
    """Mean absolute percentage error over non-zero actuals (None if all zero)."""
    y = np.asarray(y, dtype=float)
    f = np.asarray(f, dtype=float)
    mask = y != 0
    if not mask.any():
        return None
    return float(np.mean(np.abs((y[mask] - f[mask]) / y[mask])) * 100)


def bias(y, f) -> float:
    """Mean of forecast minus actual: positive means over-forecasting."""
    return float(np.mean(np.asarray(f) - np.asarray(y)))


def mase_scale(train, m: int) -> float:
    """In-sample MAE of the seasonal naive (or naive if too short)."""
    train = np.asarray(train, dtype=float)
    lag = m if len(train) > m else 1
    diffs = np.abs(train[lag:] - train[:-lag])
    scale = float(diffs.mean()) if len(diffs) else 0.0
    return scale if scale > 0 else 1.0


@dataclass
class Fold:
    train_end: int  # index of the first test point
    actual: list[float]
    forecast: list[float]


@dataclass
class ModelScore:
    model: str
    mae: float
    rmse: float
    mape: float | None
    mase: float
    bias: float
    folds: list[Fold] = field(default_factory=list)

    def row(self) -> dict:
        return {
            "model": self.model,
            "mae": round(self.mae, 2),
            "rmse": round(self.rmse, 2),
            "mape": None if self.mape is None else round(self.mape, 2),
            "mase": round(self.mase, 3),
            "bias": round(self.bias, 2),
        }


def origins(n: int, horizon: int, folds: int, min_train: int) -> list[int]:
    """Start indices of each test window, oldest first, non-overlapping."""
    if horizon < 1 or folds < 1:
        raise ValueError("horizon and folds must be at least 1")
    starts = [n - horizon * (i + 1) for i in range(folds)]
    starts = [s for s in starts if s >= min_train]
    if not starts:
        raise ValueError(
            f"series of {n} points is too short for {folds} fold(s) of {horizon} "
            f"with at least {min_train} training points"
        )
    return sorted(starts)


def backtest(y, model_factory, horizon: int, folds: int, m: int) -> ModelScore:
    """Fit on y[:s] and forecast y[s:s+horizon] for each origin s.

    model_factory() must return a fresh model each time so nothing learned on
    one fold leaks into the next.
    """
    y = np.asarray(y, dtype=float)
    probe = model_factory()
    starts = origins(len(y), horizon, folds, probe.min_length())
    acts, fcs, scaled, fold_rows = [], [], [], []
    for s in starts:
        train, test = y[:s], y[s: s + horizon]
        fc = model_factory().fit(train).predict(len(test))
        acts.append(test)
        fcs.append(fc)
        scaled.append(mae(test, fc) / mase_scale(train, m))
        fold_rows.append(Fold(s, test.tolist(), [round(float(v), 3) for v in fc]))
    a = np.concatenate(acts)
    f = np.concatenate(fcs)
    return ModelScore(probe.name, mae(a, f), rmse(a, f), mape(a, f), float(np.mean(scaled)), bias(a, f), fold_rows)


def factories(m: int, n_train: int):
    """One zero-argument factory per candidate model."""
    out = []
    for proto in candidates(m, n_train):
        out.append(_factory_for(proto))
    return out


def _factory_for(proto: Model):
    cls = type(proto)
    if isinstance(proto, SeasonalNaive):
        return lambda: SeasonalNaive(proto.m)
    if hasattr(proto, "k"):
        return lambda: cls(proto.k)
    if hasattr(proto, "seasonal"):
        return lambda: cls(proto.m, seasonal=proto.seasonal)
    return cls


def compare(y, horizon: int, folds: int, m: int) -> list[ModelScore]:
    """Backtest every candidate that fits the shortest training window; best first."""
    n_train = len(y) - horizon * folds
    if n_train < 2:
        raise ValueError("series too short for this horizon and number of folds")
    scores = []
    for fac in factories(m, n_train):
        try:
            scores.append(backtest(y, fac, horizon, folds, m))
        except ValueError:
            continue
    if not scores:
        raise ValueError("no model could be backtested on this series")
    return sorted(scores, key=lambda s: (s.mase, s.mae))
