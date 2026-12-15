import numpy as np
import pytest

from salesforecast.backtest import backtest, compare, mape, mase_scale, origins
from salesforecast.data import synthetic_sales, to_series
from salesforecast.forecast import auto_forecast
from salesforecast.models import Model, Naive


def test_metrics_on_known_values():
    assert mape([100, 200, 0], [110, 180, 5]) == pytest.approx(10.0)
    assert mape([0, 0], [1, 2]) is None
    assert mase_scale([1, 2, 3, 4], 1) == 1.0


def test_origins_are_non_overlapping_and_respect_min_train():
    assert origins(20, 4, 3, 5) == [8, 12, 16]
    assert origins(20, 4, 5, 5) == [8, 12, 16]  # the 4th and 5th would leave too little training data
    with pytest.raises(ValueError, match="too short"):
        origins(6, 4, 2, 5)


class Spy(Model):
    """Records the training length it saw, to prove there is no look-ahead."""

    seen: list = []
    name = "spy"

    def _insample(self, y):
        return np.full(len(y), np.nan)

    def _fit(self, y):
        Spy.seen.append(len(y))

    def predict(self, h):
        return np.repeat(self._y[-1], h)


def test_backtest_never_trains_on_the_test_window():
    Spy.seen = []
    y = np.arange(30, dtype=float)
    score = backtest(y, Spy, horizon=5, folds=3, m=1)
    assert Spy.seen == [15, 20, 25]  # one fresh fit per fold, each ending before its test window
    for fold in score.folds:
        assert fold.actual[0] == fold.train_end  # value equals its index in this series
        assert fold.forecast[0] == fold.train_end - 1  # last training value


def test_backtest_naive_on_a_line_has_known_error():
    y = np.arange(40, dtype=float)
    s = backtest(y, Naive, horizon=4, folds=2, m=1)
    assert s.mae == pytest.approx(2.5)  # errors 1,2,3,4 per fold
    assert s.bias == pytest.approx(-2.5)


def test_seasonal_model_wins_on_seasonal_data():
    s, _ = to_series(synthetic_sales(seed=11))
    scores = compare(s.to_numpy(dtype=float), horizon=8, folds=3, m=52)
    assert scores[0].model == "ets_seasonal"
    assert scores[0].mase < 1


def test_auto_forecast_shape_and_dates():
    s, _ = to_series(synthetic_sales(periods=130, seed=5))
    res = auto_forecast(s, "W", horizon=6, m=52, folds=2)
    t = res.table
    assert len(t) == 6
    assert (t.period.diff().dropna().dt.days == 7).all()
    assert t.period.iloc[0] > s.index[-1]
    assert (t.lower <= t.forecast).all() and (t.forecast <= t.upper).all()
    assert res.improvement_vs_baseline_pct is not None
