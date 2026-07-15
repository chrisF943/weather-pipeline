"""Feature engineering for hourly weather forecasting.

Builds lag features, rolling-window statistics, and calendar features
per city. Also constructs 6h-ahead and 24h-ahead target columns via
negative shifts on the temperature series.
"""

from __future__ import annotations

import logging
from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


LAG_HOURS: Tuple[int, ...] = (1, 3, 6, 24)
ROLLING_WINDOWS: Tuple[int, ...] = (6,)
BASE_COLUMNS: Tuple[str, ...] = ("temperature_c", "humidity_pct", "pressure_hpa")


def build_feature_frame(
    df: pd.DataFrame,
    base_columns: Iterable[str] = BASE_COLUMNS,
    lag_hours: Iterable[int] = LAG_HOURS,
    rolling_windows: Iterable[int] = ROLLING_WINDOWS,
) -> pd.DataFrame:
    """Construct the lag/rolling/calendar feature frame from a clean observations DF.

    Args:
        df: DataFrame with at least `timestamp`, `city`, and the base numeric columns.
            Timestamps must be tz-aware UTC.
        base_columns: Which numeric columns to generate lag/rolling features for.
        lag_hours: Lag offsets (in hours) to compute.
        rolling_windows: Window sizes (in hours) for rolling mean/std.

    Returns:
        A DataFrame indexed by `(city, timestamp)` containing the engineered
        features plus the original `base_columns` and the calendar columns
        `hour_of_day`, `day_of_week`, `month`.
    """

    if df.empty:
        return pd.DataFrame()

    df = df.copy()
    # Force tz-aware UTC timestamps up-front. We need this for the reindex
    # in the per-city loop below — a tz-naive index cannot be reindexed
    # against a tz-aware hourly grid (pandas will return all NaN).
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp"])

    df = df.sort_values(["city", "timestamp"]).reset_index(drop=True)

    pieces: List[pd.DataFrame] = []
    for _, group in df.groupby("city", sort=False):
        g = group.sort_values("timestamp").set_index("timestamp")
        # Make the index regular hourly so rolling windows line up;
        # we don't impute here — NaNs will be dropped later in training.
        g = g.reindex(_hourly_index(group))
        for col in base_columns:
            if col not in g.columns:
                continue
            for lag in lag_hours:
                g[f"{col}_lag_{lag}"] = g[col].shift(lag)
            for window in rolling_windows:
                g[f"{col}_roll_mean_{window}"] = (
                    g[col].rolling(window=window, min_periods=1).mean()
                )
                g[f"{col}_roll_std_{window}"] = (
                    g[col].rolling(window=window, min_periods=1).std()
                )
        # Calendar features (using the index's UTC time)
        idx = g.index
        g["hour_of_day"] = idx.hour
        g["day_of_week"] = idx.dayofweek
        g["month"] = idx.month
        g["city"] = group["city"].iloc[0]
        pieces.append(g)

    out = pd.concat(pieces)
    out = out.reset_index().rename(columns={"index": "timestamp"})
    out = out.sort_values(["city", "timestamp"]).reset_index(drop=True)
    return out


def build_targets(
    df: pd.DataFrame,
    horizons: Iterable[int] = (6, 24),
    target_column: str = "temperature_c",
) -> pd.DataFrame:
    """Add `target_t<H>` columns by negative-shifting the target column per city.

    Args:
        df: DataFrame sorted by `(city, timestamp)`.
        horizons: Forecast horizons in hours. Default `(6, 24)`.
        target_column: Which column to shift. Defaults to `temperature_c`.

    Returns:
        A new DataFrame with one `target_t<H>` column per horizon. Rows where
        any target is NaN are dropped.
    """

    if df.empty:
        return df.copy()

    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    df = df.sort_values(["city", "timestamp"]).reset_index(drop=True)
    for h in horizons:
        df[f"target_t{h}"] = df.groupby("city")[target_column].shift(-h)

    before = len(df)
    df = df.dropna(subset=[f"target_t{h}" for h in horizons])
    logger.info(
        "build_targets: kept %d / %d rows (dropped rows with NaN target).",
        len(df),
        before,
    )
    return df.reset_index(drop=True)


def _hourly_index(group: pd.DataFrame) -> pd.DatetimeIndex:
    """Build a regular hourly index covering the group's time span.

    If the group has fewer than 2 timestamps, returns the original index.
    """

    ts = pd.to_datetime(group["timestamp"], utc=True).sort_values()
    if len(ts) < 2:
        return pd.DatetimeIndex(ts)
    start = ts.iloc[0].floor("h")
    end = ts.iloc[-1].ceil("h")
    return pd.date_range(start=start, end=end, freq="h", tz="UTC")


__all__ = [
    "LAG_HOURS",
    "ROLLING_WINDOWS",
    "BASE_COLUMNS",
    "build_feature_frame",
    "build_targets",
]
