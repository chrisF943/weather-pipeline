"""Tests for the feature engineering module."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from modeling.features import (
    LAG_HOURS,
    ROLLING_WINDOWS,
    build_feature_frame,
    build_targets,
)


def _make_series(n: int = 48, city: str = "X") -> pd.DataFrame:
    """Build a clean hourly temperature/humidity/pressure series."""

    base = datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc)
    rows = []
    for i in range(n):
        rows.append(
            {
                "city": city,
                "timestamp": base + timedelta(hours=i),
                "temperature_c": 15.0 + 0.1 * i,
                "humidity_pct": 60.0 + 0.05 * i,
                "pressure_hpa": 1010.0 + 0.02 * i,
                "weather_condition": "clear",
            }
        )
    return pd.DataFrame(rows)


def test_lag_columns_have_correct_shift():
    """Lag features correspond to the requested offsets."""

    df = _make_series(n=72)
    feats = build_feature_frame(df)
    for col in ("temperature_c", "humidity_pct", "pressure_hpa"):
        for lag in LAG_HOURS:
            assert f"{col}_lag_{lag}" in feats.columns
    # Spot-check: temperature_lag_24 should match temperature_c shifted forward 24h
    merged = df.merge(feats, on=["city", "timestamp"], suffixes=("", "_f"))
    sample = merged.dropna(subset=["temperature_c_lag_24"]).iloc[0]
    expected = df[df["timestamp"] == sample["timestamp"] - pd.Timedelta(hours=24)][
        "temperature_c"
    ].iloc[0]
    assert sample["temperature_c_lag_24"] == pytest.approx(expected, rel=1e-6)


def test_rolling_stats_columns_present_and_correct():
    """Rolling mean/std columns exist and match pandas .rolling().mean()."""

    df = _make_series(n=72)
    feats = build_feature_frame(df)
    for col in ("temperature_c", "humidity_pct", "pressure_hpa"):
        for w in ROLLING_WINDOWS:
            assert f"{col}_roll_mean_{w}" in feats.columns
            assert f"{col}_roll_std_{w}" in feats.columns

    # Independently compute the rolling mean on the regular hourly grid
    g = df.set_index("timestamp").sort_index()
    expected_mean = g["temperature_c"].rolling(window=6, min_periods=1).mean()
    # Pick a value near the middle
    sample_ts = expected_mean.index[10]
    actual = feats.loc[
        (feats["timestamp"] == sample_ts), "temperature_c_roll_mean_6"
    ].iloc[0]
    assert actual == pytest.approx(expected_mean.iloc[10], rel=1e-6)


def test_calendar_features_present():
    """`hour_of_day`, `day_of_week`, `month` are derived from the timestamp."""

    df = _make_series(n=24)
    feats = build_feature_frame(df)
    assert "hour_of_day" in feats.columns
    assert "day_of_week" in feats.columns
    assert "month" in feats.columns
    assert feats["hour_of_day"].dropna().between(0, 23).all()
    assert feats["day_of_week"].dropna().between(0, 6).all()
    assert feats["month"].dropna().between(1, 12).all()


def test_build_targets_uses_negative_shifts():
    """`build_targets` adds `target_t6` and `target_t24` as negative shifts."""

    df = _make_series(n=80)
    df = df.sort_values(["city", "timestamp"]).reset_index(drop=True)
    targets = build_targets(df, horizons=(6, 24))
    assert "target_t6" in targets.columns
    assert "target_t24" in targets.columns
    # The last 6 rows (for t6) and last 24 rows (for t24) must be NaN and dropped
    assert targets["target_t6"].isna().sum() == 0
    assert targets["target_t24"].isna().sum() == 0
    # Verify the shift: target_t6[i] == temperature_c[i+6]
    for i in range(5):
        assert targets.iloc[i]["target_t6"] == pytest.approx(
            df.iloc[i + 6]["temperature_c"], rel=1e-6
        )
        assert targets.iloc[i]["target_t24"] == pytest.approx(
            df.iloc[i + 24]["temperature_c"], rel=1e-6
        )


def test_build_feature_frame_empty_input():
    """Empty input → empty feature frame with no errors."""

    out = build_feature_frame(pd.DataFrame())
    assert out.empty


def test_sparse_offgrid_series_yields_trainable_rows():
    """3-hourly, off-the-hour readings (real OpenWeather shape) still produce lags.

    Regression: gaps on the hourly grid made `*_lag_1` 100% NaN, so training
    dropped every row. Off-grid timestamps were also silently lost in reindex.
    """

    base = datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc)
    rows = [
        {
            "city": "X",
            "timestamp": base + timedelta(hours=3 * i, minutes=7),  # off the hour
            "temperature_c": 15.0 + i,
            "humidity_pct": 60.0,
            "pressure_hpa": 1010.0,
        }
        for i in range(20)
    ]
    feats = build_feature_frame(pd.DataFrame(rows))

    # Every reading survives (snapped to the hour, not dropped by reindex).
    assert feats["temperature_c"].notna().sum() >= len(rows)
    # Gaps are filled, so hourly lags exist past the warm-up window.
    after_warmup = feats[feats["timestamp"] >= base + timedelta(hours=24)]
    assert after_warmup["temperature_c_lag_1"].notna().all()
    assert after_warmup["temperature_c_lag_24"].notna().all()
