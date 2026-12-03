"""Forecasts come from measured observations only, at the models' own horizons."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd
import responses

from modeling.predict import make_forecasts
from modeling.train import train_models
from storage.db import init_db
from storage.upsert import count_predictions, upsert_observations


def _hourly_series(end: pd.Timestamp, hours: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(seed=7)
    rows = []
    for i in range(hours):
        ts = end - pd.Timedelta(hours=hours - 1 - i)
        temp = 15.0 + 5.0 * np.sin(2 * np.pi * ts.hour / 24.0) + rng.normal(0, 0.3)
        rows.append(
            {
                "city": "Tokyo",
                # Real readings land a few minutes past the hour.
                "timestamp": ts + pd.Timedelta(minutes=4),
                "temperature_c": float(temp),
                "feels_like_c": float(temp - 0.5),
                "humidity_pct": 60.0 + rng.normal(0, 0.5),
                "pressure_hpa": 1012.0 + rng.normal(0, 0.5),
                "wind_speed_mps": 3.0,
                "wind_direction_deg": 180.0,
                "weather_condition": "clear",
                "cloudiness_pct": 50.0,
                "visibility_m": 10000.0,
                "anomaly_flag": False,
                "anomaly_reason": None,
            }
        )
    return pd.DataFrame(rows)


def _seed_and_train(url, artifacts, end):
    init_db(url)
    upsert_observations(_hourly_series(end))
    train_models(artifacts_dir=str(artifacts), force=True)


def test_forecasts_from_latest_observation_at_model_horizons(sqlite_memory_url, temp_artifacts_dir):
    latest_hour = pd.Timestamp.now(tz="UTC").floor("h")
    _seed_and_train(sqlite_memory_url, temp_artifacts_dir, latest_hour)

    # No HTTP mocks registered: any call to OpenWeather fails the test.
    with responses.RequestsMock():
        out = make_forecasts(artifacts_dir=str(temp_artifacts_dir))

    assert sorted(out["lead_hours"]) == [6, 24]
    for _, row in out.iterrows():
        assert row["predicted_for_timestamp"] == latest_hour + timedelta(hours=int(row["lead_hours"]))
        assert np.isfinite(row["predicted_temperature"])
    assert count_predictions() == 2


def test_forecasts_from_consecutive_runs_are_kept(sqlite_memory_url, temp_artifacts_dir):
    latest_hour = pd.Timestamp.now(tz="UTC").floor("h")
    _seed_and_train(sqlite_memory_url, temp_artifacts_dir, latest_hour - pd.Timedelta(hours=1))
    make_forecasts(artifacts_dir=str(temp_artifacts_dir))

    upsert_observations(_hourly_series(latest_hour, hours=1))
    make_forecasts(artifacts_dir=str(temp_artifacts_dir))

    assert count_predictions() == 4


def test_city_with_stale_data_is_skipped(sqlite_memory_url, temp_artifacts_dir):
    _seed_and_train(sqlite_memory_url, temp_artifacts_dir, pd.Timestamp.now(tz="UTC").floor("h") - pd.Timedelta(days=2))

    out = make_forecasts(artifacts_dir=str(temp_artifacts_dir))

    assert out.empty
    assert count_predictions() == 0
