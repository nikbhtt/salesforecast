import pandas as pd
import pytest

from salesforecast.data import DataError, synthetic_sales, to_series


def test_same_week_rows_are_summed_and_gaps_filled():
    df = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-03", "2024-01-15", "2024-01-29"],
            "qty": [5, 7, 4, 10],
        }
    )
    s, rep = to_series(df, freq="W")
    assert list(s.index.strftime("%Y-%m-%d")) == ["2024-01-01", "2024-01-08", "2024-01-15", "2024-01-22", "2024-01-29"]
    assert s.tolist() == [12.0, 0.0, 4.0, 0.0, 10.0]
    assert rep.duplicates_summed == 1
    assert rep.gaps_filled == 2


def test_monthly_aggregation():
    df = pd.DataFrame({"date": ["2024-01-05", "2024-01-20", "2024-03-02"], "qty": [1, 2, 3]})
    s, _ = to_series(df, freq="M")
    assert s.tolist() == [3.0, 0.0, 3.0]


def test_negative_values_rejected_unless_allowed():
    df = pd.DataFrame({"date": ["2024-01-01", "2024-01-08"], "qty": [5, -2]})
    with pytest.raises(DataError, match="negative"):
        to_series(df)
    s, rep = to_series(df, allow_negative=True)
    assert rep.negatives == 1 and s.sum() == 3


@pytest.mark.parametrize(
    "df,msg",
    [
        (pd.DataFrame({"day": ["2024-01-01"], "qty": [1]}), "missing column"),
        (pd.DataFrame({"date": ["not a date"], "qty": [1]}), "unreadable date"),
        (pd.DataFrame({"date": ["2024-01-01"], "qty": ["ten"]}), "non-numeric"),
    ],
)
def test_bad_input_gives_clear_error(df, msg):
    with pytest.raises(DataError, match=msg):
        to_series(df)


def test_synthetic_data_is_seeded():
    a = synthetic_sales(seed=3)
    b = synthetic_sales(seed=3)
    assert a.equals(b) and len(a) == 156 and (a.qty >= 0).all()
