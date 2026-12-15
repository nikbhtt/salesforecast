import numpy as np
import pytest

from salesforecast.models import ETS, MovingAverage, Naive, SeasonalNaive, candidates


def test_naive_and_moving_average():
    y = [1, 2, 3, 4, 10]
    assert Naive().fit(y).predict(3).tolist() == [10, 10, 10]
    assert MovingAverage(4).fit(y).predict(2).tolist() == [4.75, 4.75]


def test_seasonal_naive_repeats_last_season():
    y = [1, 2, 3, 4, 5, 6, 7]
    assert SeasonalNaive(3).fit(y).predict(5).tolist() == [5, 6, 7, 5, 6]


def test_too_short_series_is_rejected():
    with pytest.raises(ValueError, match="at least"):
        SeasonalNaive(12).fit([1, 2, 3])


def test_intervals_widen_with_horizon_and_never_go_negative():
    rng = np.random.default_rng(0)
    y = 5 + rng.normal(0, 3, 60)
    lo, hi = Naive().fit(y).interval(6, 0.9)
    widths = hi - lo
    assert all(widths[i] <= widths[i + 1] for i in range(5))
    assert (lo >= 0).all()


def test_ets_follows_a_seasonal_pattern():
    t = np.arange(48)
    y = 100 + 20 * np.sin(2 * np.pi * t / 12)
    fc = ETS(12).fit(y).predict(12)
    expected = 100 + 20 * np.sin(2 * np.pi * np.arange(48, 60) / 12)
    assert np.abs(fc - expected).max() < 3


def test_candidates_depend_on_history_length():
    short = {m.name for m in candidates(52, 30)}
    long = {m.name for m in candidates(52, 120)}
    assert "ets_seasonal" not in short and "seasonal_naive" not in short
    assert {"ets_seasonal", "seasonal_naive"} <= long
