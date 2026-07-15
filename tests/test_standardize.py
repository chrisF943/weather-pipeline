"""Tests for the standardization layer."""

from __future__ import annotations

from datetime import timezone

import numpy as np
import pandas as pd
import pytest

from processing.standardize import (
    CANONICAL_COLUMNS,
    clean_records,
    standardize_record,
)


def test_standardize_record_handles_kelvin_defensively():
    """A temperature >200 °C is treated as Kelvin and converted."""

    rec = {"timestamp": "2024-06-01T00:00:00Z", "city": "X", "temperature_c": 300.0}
    out = standardize_record(rec)
    assert out["temperature_c"] == pytest.approx(300.0 - 273.15, rel=1e-6)


def test_standardize_record_preserves_celsius():
    """A normal Celsius value is unchanged."""

    rec = {"timestamp": "2024-06-01T00:00:00Z", "city": "X", "temperature_c": 20.0}
    out = standardize_record(rec)
    assert out["temperature_c"] == 20.0


def test_clean_records_returns_dataframe_with_canonical_columns(sample_raw_records):
    """`clean_records` returns all canonical columns plus anomaly fields."""

    df = clean_records(sample_raw_records)
    for col in CANONICAL_COLUMNS:
        assert col in df.columns
    assert "anomaly_flag" in df.columns
    assert "anomaly_reason" in df.columns
    assert not df.empty
    assert df["city"].nunique() == 2  # London + Tokyo


def test_clean_records_dedups_on_city_timestamp():
    """Duplicate (city, timestamp) keys are reduced to one row, latest wins."""

    dup = [
        {
            "timestamp": "2024-06-01T00:00:00Z",
            "city": "X",
            "temperature_c": 10.0,
        },
        {
            "timestamp": "2024-06-01T00:00:00Z",
            "city": "X",
            "temperature_c": 20.0,  # later; should win
        },
    ]
    df = clean_records(dup)
    assert len(df) == 1
    # Latest record wins (sort by timestamp ascending then drop_duplicates keep='last')
    assert df.iloc[0]["temperature_c"] == 20.0


def test_clean_records_interpolates_missing_per_city():
    """Missing numeric values are forward-filled + linearly interpolated."""

    base = pd.date_range("2024-06-01", periods=5, freq="3h", tz="UTC")
    recs = [
        {"timestamp": ts.isoformat(), "city": "X", "temperature_c": v}
        for ts, v in zip(base, [10.0, None, 14.0, None, 18.0])
    ]
    df = clean_records(recs)
    temps = df["temperature_c"].tolist()
    # After ffill + interpolate we expect a smooth sequence
    assert temps[0] == 10.0
    assert temps[1] == pytest.approx(12.0, rel=1e-6)
    assert temps[3] == pytest.approx(16.0, rel=1e-6)


def test_anomalies_are_flagged_not_dropped():
    """Out-of-range temperature/humidity/pressure get anomaly_flag=True, but kept."""

    recs = [
        {
            "timestamp": "2024-06-01T00:00:00Z",
            "city": "X",
            "temperature_c": 200.0,  # 200 C — clearly out of range
        },
        {
            "timestamp": "2024-06-01T03:00:00Z",
            "city": "X",
            "temperature_c": 10.0,
            "humidity_pct": 250.0,  # out of range
        },
        {
            "timestamp": "2024-06-01T06:00:00Z",
            "city": "X",
            "temperature_c": 10.0,
            "humidity_pct": 50.0,
            "pressure_hpa": 500.0,  # out of range
        },
    ]
    df = clean_records(recs)
    assert len(df) == 3  # nothing dropped
    assert df["anomaly_flag"].sum() == 3
    reasons_blob = " | ".join(df["anomaly_reason"].dropna().astype(str))
    assert "temperature_out_of_range" in reasons_blob
    assert "humidity_out_of_range" in reasons_blob
    assert "pressure_out_of_range" in reasons_blob


def test_clean_records_empty_input_returns_empty_dataframe():
    """`clean_records([])` returns a DataFrame with the canonical columns."""

    df = clean_records([])
    assert isinstance(df, pd.DataFrame)
    for col in CANONICAL_COLUMNS:
        assert col in df.columns
    assert df.empty


def test_clean_records_utc_timestamp():
    """The output timestamp is a tz-aware UTC pandas Timestamp."""

    df = clean_records(
        [
            {
                "timestamp": "2024-06-01T00:00:00+02:00",
                "city": "X",
                "temperature_c": 10.0,
            }
        ]
    )
    assert df.iloc[0]["timestamp"].tzinfo is not None
    # 2024-06-01T00:00:00+02:00 == 2024-05-31T22:00:00 UTC
    assert df.iloc[0]["timestamp"].tz_convert("UTC").hour == 22
    assert df.iloc[0]["timestamp"].tz_convert("UTC").day == 31
