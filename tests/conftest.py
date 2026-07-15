"""Shared pytest fixtures for the weather pipeline test suite."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator, List

import pandas as pd
import pytest


# Ensure the project root is on sys.path so `import config`, `import storage`
# etc. work regardless of where pytest is invoked from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(autouse=True)
def _reset_storage_engine() -> Iterator[None]:
    """Reset the cached storage engine between tests so each one starts clean."""

    from storage import db as storage_db

    storage_db.reset_engine_for_tests()
    yield
    storage_db.reset_engine_for_tests()


@pytest.fixture
def sqlite_memory_url() -> str:
    """In-memory SQLite URL used by storage tests."""

    return "sqlite:///:memory:"


@pytest.fixture
def sample_raw_records() -> List[dict]:
    """A small list of raw OpenWeather-shaped records for standardization tests."""

    base = datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc)
    return [
        {
            "timestamp": (base).isoformat(),
            "city": "London",
            "temperature_c": 15.0,
            "feels_like_c": 14.0,
            "humidity_pct": 80.0,
            "pressure_hpa": 1012.0,
            "wind_speed_mps": 3.0,
            "wind_direction_deg": 180.0,
            "weather_condition": "cloudy",
            "cloudiness_pct": 75.0,
            "visibility_m": 10000.0,
        },
        {
            "timestamp": (base + timedelta(hours=3)).isoformat(),
            "city": "London",
            "temperature_c": 17.0,
            "feels_like_c": 16.0,
            "humidity_pct": 70.0,
            "pressure_hpa": 1013.0,
            "wind_speed_mps": 4.0,
            "wind_direction_deg": 200.0,
            "weather_condition": "clear",
            "cloudiness_pct": 20.0,
            "visibility_m": 10000.0,
        },
        {
            "timestamp": (base + timedelta(hours=6)).isoformat(),
            "city": "London",
            "temperature_c": 19.0,
            "feels_like_c": 18.0,
            "humidity_pct": 60.0,
            "pressure_hpa": 1014.0,
            "wind_speed_mps": 5.0,
            "wind_direction_deg": 220.0,
            "weather_condition": "clear",
            "cloudiness_pct": 10.0,
            "visibility_m": 10000.0,
        },
        {
            "timestamp": (base + timedelta(hours=9)).isoformat(),
            "city": "Tokyo",
            "temperature_c": 25.0,
            "feels_like_c": 26.0,
            "humidity_pct": 65.0,
            "pressure_hpa": 1008.0,
            "wind_speed_mps": 2.0,
            "wind_direction_deg": 90.0,
            "weather_condition": "rain",
            "cloudiness_pct": 90.0,
            "visibility_m": 5000.0,
        },
    ]


@pytest.fixture
def sample_standardized_df() -> pd.DataFrame:
    """A small standardized DataFrame for upsert tests."""

    base = datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc)
    rows = []
    for i in range(6):
        rows.append(
            {
                "timestamp": base + timedelta(hours=i),
                "city": "London",
                "temperature_c": 15.0 + i,
                "feels_like_c": 14.0 + i,
                "humidity_pct": 80.0,
                "pressure_hpa": 1012.0,
                "wind_speed_mps": 3.0,
                "wind_direction_deg": 180.0,
                "weather_condition": "cloudy",
                "cloudiness_pct": 75.0,
                "visibility_m": 10000.0,
                "anomaly_flag": False,
                "anomaly_reason": None,
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def temp_artifacts_dir(tmp_path: Path) -> Path:
    """Per-test model artifact directory."""

    d = tmp_path / "artifacts"
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture
def openweather_current_payload() -> dict:
    """A realistic /weather response payload."""

    return {
        "coord": {"lon": -0.13, "lat": 51.51},
        "weather": [{"id": 800, "main": "Clear", "description": "clear sky"}],
        "main": {
            "temp": 288.15,  # 15 C
            "feels_like": 287.04,
            "humidity": 82,
            "pressure": 1012,
        },
        "wind": {"speed": 3.6, "deg": 180},
        "clouds": {"all": 0},
        "visibility": 10000,
        "dt": 1717200000,  # 2024-06-01 00:00:00 UTC
        "name": "London",
    }


@pytest.fixture
def openweather_forecast_payload() -> dict:
    """A realistic /forecast response payload with 3-hour entries."""

    return {
        "city": {"id": 2643743, "name": "London"},
        "list": [
            {
                "dt": 1717200000 + i * 3 * 3600,
                "main": {
                    "temp": 288.0 + i,
                    "feels_like": 287.0 + i,
                    "humidity": 70 + i,
                    "pressure": 1012,
                },
                "weather": [{"description": "clear sky" if i % 2 == 0 else "few clouds"}],
                "wind": {"speed": 3.0 + i * 0.1, "deg": 180},
                "clouds": {"all": 20 * i},
                "visibility": 10000,
            }
            for i in range(8)
        ],
    }
