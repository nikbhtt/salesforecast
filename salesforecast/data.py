"""Loading, cleaning and generating sales series."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

FREQS = {"D": "D", "W": "W-MON", "M": "MS"}
SEASON = {"D": 7, "W": 52, "M": 12}


class DataError(ValueError):
    """Raised when the input cannot be turned into a usable series."""


@dataclass
class CleanReport:
    rows_in: int = 0
    duplicates_summed: int = 0
    gaps_filled: int = 0
    negatives: int = 0
    notes: list[str] = field(default_factory=list)


def season_length(freq: str) -> int:
    if freq not in SEASON:
        raise DataError(f"unknown frequency {freq!r}; use one of {sorted(SEASON)}")
    return SEASON[freq]


def to_series(
    df: pd.DataFrame,
    date_col: str = "date",
    value_col: str = "qty",
    freq: str = "W",
    allow_negative: bool = False,
) -> tuple[pd.Series, CleanReport]:
    """Aggregate raw sales rows to a regular series.

    Rows on the same period are summed (that is what an order log looks like).
    Missing periods become 0 because "no rows" means "no sales" in a sales log.
    Negative values (returns) are rejected unless allow_negative is set.
    """
    if freq not in FREQS:
        raise DataError(f"unknown frequency {freq!r}; use one of {sorted(FREQS)}")
    for col in (date_col, value_col):
        if col not in df.columns:
            raise DataError(f"missing column {col!r}; found {list(df.columns)}")
    rep = CleanReport(rows_in=len(df))
    if df.empty:
        raise DataError("no rows")
    dates = pd.to_datetime(df[date_col], errors="coerce")
    bad = int(dates.isna().sum())
    if bad:
        raise DataError(f"{bad} row(s) have an unreadable date")
    values = pd.to_numeric(df[value_col], errors="coerce")
    if values.isna().any():
        raise DataError(f"{int(values.isna().sum())} row(s) have a non-numeric {value_col}")
    rep.negatives = int((values < 0).sum())
    if rep.negatives and not allow_negative:
        raise DataError(
            f"{rep.negatives} negative value(s); pass allow_negative=True if they are returns"
        )
    s = pd.Series(values.to_numpy(dtype=float), index=dates)
    # Weeks run Monday to Sunday and are labelled by their Monday.
    period = s.index.to_period({"D": "D", "W": "W-SUN", "M": "M"}[freq]).start_time
    rep.duplicates_summed = int(len(s) - period.nunique())
    agg = s.groupby(period).sum().sort_index()
    full = pd.date_range(agg.index.min(), agg.index.max(), freq=FREQS[freq])
    rep.gaps_filled = int(len(full) - len(agg))
    out = agg.reindex(full, fill_value=0.0)
    out.index.name = "period"
    out.name = value_col
    if rep.gaps_filled:
        rep.notes.append(f"{rep.gaps_filled} empty period(s) filled with 0")
    return out, rep


def split_by(df: pd.DataFrame, key: str) -> dict[str, pd.DataFrame]:
    if key not in df.columns:
        raise DataError(f"missing column {key!r}")
    return {str(k): g for k, g in df.groupby(key, sort=True)}


def synthetic_sales(
    periods: int = 156,
    freq: str = "W",
    level: float = 200.0,
    trend: float = 0.8,
    season_amp: float = 40.0,
    noise: float = 8.0,
    seed: int = 7,
    start: str = "2023-01-02",
) -> pd.DataFrame:
    """Weekly-style sales with trend, yearly seasonality and noise (seeded)."""
    rng = np.random.default_rng(seed)
    m = season_length(freq)
    t = np.arange(periods)
    y = level + trend * t + season_amp * np.sin(2 * np.pi * t / m) + rng.normal(0, noise, periods)
    y = np.clip(np.round(y), 0, None)
    idx = pd.date_range(start, periods=periods, freq=FREQS[freq])
    return pd.DataFrame({"date": idx.strftime("%Y-%m-%d"), "qty": y.astype(int)})
