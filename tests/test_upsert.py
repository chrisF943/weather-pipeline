"""Tests for the storage upsert helpers (against an in-memory SQLite DB)."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import pytest

from storage.db import init_db, session_scope
from storage.schema import WeatherObservation, WeatherPrediction
from storage.upsert import (
    upsert_observations,
    upsert_predictions,
    count_observations,
    count_predictions,
)


@pytest.fixture
def initialized_db(sqlite_memory_url):
    """Initialize the schema on a fresh in-memory SQLite DB."""

    init_db(sqlite_memory_url)
    return sqlite_memory_url


def test_upsert_observations_inserts_then_updates(initialized_db, sample_standardized_df):
    """Re-inserting the same keys updates the existing row instead of duplicating."""

    n1 = upsert_observations(sample_standardized_df)
    assert n1 == len(sample_standardized_df)
    assert count_observations() == len(sample_standardized_df)

    # Update one row's temperature and re-upsert
    updated = sample_standardized_df.copy()
    updated.loc[0, "temperature_c"] = 999.0
    updated.loc[0, "weather_condition"] = "storm"
    n2 = upsert_observations(updated)
    assert n2 == len(updated)
    # No duplicates
    assert count_observations() == len(updated)

    with session_scope() as session:
        row = (
            session.query(WeatherObservation)
            .order_by(WeatherObservation.timestamp.asc())
            .first()
        )
        assert row.temperature_c == pytest.approx(999.0)
        assert row.weather_condition == "storm"


def test_upsert_observations_handles_empty_dataframe(initialized_db):
    """Upserting an empty DataFrame is a no-op."""

    assert upsert_observations(pd.DataFrame()) == 0
    assert count_observations() == 0


def test_upsert_predictions_inserts_then_updates(initialized_db):
    """The same prediction key gets updated, not duplicated."""

    base = datetime(2024, 6, 1, 12, 0, tzinfo=timezone.utc)
    df = pd.DataFrame(
        [
            {
                "city": "London",
                "predicted_for_timestamp": base,
                "predicted_temperature": 10.0,
                "lead_hours": 24,
                "model_version": "v1",
                "generated_at": base,
            },
            {
                "city": "London",
                "predicted_for_timestamp": base + pd.Timedelta(hours=1),
                "predicted_temperature": 11.0,
                "lead_hours": 24,
                "model_version": "v1",
                "generated_at": base,
            },
        ]
    )
    n1 = upsert_predictions(df)
    assert n1 == 2
    assert count_predictions() == 2

    # Re-upsert with different temperatures
    df.loc[0, "predicted_temperature"] = 99.0
    n2 = upsert_predictions(df)
    assert n2 == 2
    assert count_predictions() == 2

    with session_scope() as session:
        first = (
            session.query(WeatherPrediction)
            .order_by(WeatherPrediction.predicted_for_timestamp.asc())
            .first()
        )
        assert first.predicted_temperature == pytest.approx(99.0)


def test_upsert_predictions_keeps_each_lead_time(initialized_db):
    """A 6h and a 24h forecast for the same hour are separate rows."""

    target = datetime(2024, 6, 2, 12, 0, tzinfo=timezone.utc)
    df = pd.DataFrame(
        [
            {
                "city": "London",
                "predicted_for_timestamp": target,
                "predicted_temperature": t,
                "lead_hours": lead,
                "model_version": "v1",
                "generated_at": target - pd.Timedelta(hours=lead),
            }
            for lead, t in ((6, 12.0), (24, 14.0))
        ]
    )
    assert upsert_predictions(df) == 2
    assert count_predictions() == 2


def test_upsert_predictions_empty(initialized_db):
    """Empty predictions DataFrame is a no-op."""

    assert upsert_predictions(pd.DataFrame()) == 0
    assert count_predictions() == 0
