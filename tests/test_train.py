"""Tests for the model training module.

We build a synthetic 200-row hourly temperature series driven by
`temp = 15 + 5*sin(2*pi*hour/24) + noise`, persist it to SQLite, then
run the full `train_models` flow.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from modeling.train import (
    GBR_DEFAULTS,
    TARGET_HORIZONS,
    is_model_fresh,
    load_latest_model,
    train_models,
)
from storage.db import init_db
from storage.upsert import upsert_observations


def _make_synthetic_observations(n: int = 240, city: str = "TestCity") -> pd.DataFrame:
    """Build an hourly temperature/humidity/pressure frame with a diurnal pattern."""

    rng = np.random.default_rng(seed=123)
    base = datetime(2024, 1, 1, 0, 0, tzinfo=timezone.utc)
    rows = []
    for i in range(n):
        hour_of_day = (base + timedelta(hours=i)).hour
        temp = 15.0 + 5.0 * np.sin(2 * np.pi * hour_of_day / 24.0) + rng.normal(0, 0.3)
        humidity = 60.0 + 10.0 * np.cos(2 * np.pi * hour_of_day / 24.0) + rng.normal(0, 0.5)
        pressure = 1012.0 + rng.normal(0, 0.5)
        rows.append(
            {
                "city": city,
                "timestamp": base + timedelta(hours=i),
                "temperature_c": float(temp),
                "feels_like_c": float(temp - 0.5),
                "humidity_pct": float(humidity),
                "pressure_hpa": float(pressure),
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


def test_train_models_end_to_end(sqlite_memory_url, temp_artifacts_dir, monkeypatch):
    """A small synthetic series produces both model files + a metrics dict."""

    # Force storage + artifacts to the temp locations
    from storage import db as storage_db

    monkeypatch.setenv("MODEL_ARTIFACTS_DIR", str(temp_artifacts_dir))
    # Re-import the config-bound defaults
    from config import get_config

    cfg = get_config()
    assert cfg.model_artifacts_dir == str(temp_artifacts_dir)

    init_db(sqlite_memory_url)
    df = _make_synthetic_observations(n=240, city="TestCity")
    n = upsert_observations(df)
    assert n == len(df)

    metrics, artifacts = train_models(artifacts_dir=str(temp_artifacts_dir), force=True)

    # Metrics: dict keyed by horizon, with MAE/RMSE/R²
    for h in TARGET_HORIZONS:
        assert h in metrics
        for key in ("mae", "rmse", "r2"):
            assert key in metrics[h]
            assert np.isfinite(metrics[h][key])

    # Both model files exist on disk
    assert artifacts.model_t6_path.exists()
    assert artifacts.model_t24_path.exists()
    assert artifacts.metrics_path.exists()
    # Metrics json has the expected structure
    payload = json.loads(artifacts.metrics_path.read_text())
    assert "t6" in payload and "t24" in payload
    assert "mae" in payload["t6"]

    # Loading the latest model round-trips
    m6, m24, loaded = load_latest_model(str(temp_artifacts_dir))
    assert m6 is not None
    assert m24 is not None
    assert loaded is not None
    assert loaded.model_version == artifacts.model_version

    # is_model_fresh should now be True (just created)
    assert is_model_fresh(str(temp_artifacts_dir), max_age_hours=24)


def test_train_models_insufficient_data(sqlite_memory_url, temp_artifacts_dir, monkeypatch):
    """Training with too few rows raises a clear error."""

    from storage import db as storage_db

    monkeypatch.setenv("MODEL_ARTIFACTS_DIR", str(temp_artifacts_dir))
    init_db(sqlite_memory_url)
    df = _make_synthetic_observations(n=20, city="Tiny")  # below MIN_ROWS_TO_TRAIN
    upsert_observations(df)

    with pytest.raises(ValueError, match="at least"):
        train_models(artifacts_dir=str(temp_artifacts_dir), force=True)
