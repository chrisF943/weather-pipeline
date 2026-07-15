"""Configuration loading for the weather pipeline.

Loads environment variables from a `.env` file (if present) via python-dotenv
and exposes them through a typed `AppConfig` dataclass.

Secrets (OpenWeather API key, Azure SQL connection string) are NEVER hardcoded;
they are read from the environment only.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv


# Default locations searched for a .env file
_PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(_PROJECT_ROOT / ".env")
load_dotenv(_PROJECT_ROOT.parent / ".env")


def _get_log_level() -> int:
    """Map the `LOG_LEVEL` env var to a logging level int, defaulting to INFO."""

    raw = os.getenv("LOG_LEVEL", "INFO").upper().strip()
    return getattr(logging, raw, logging.INFO)


# Configure the root logger exactly once at import time.
logging.basicConfig(
    level=_get_log_level(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def _parse_cities(raw: Optional[str]) -> List[str]:
    """Parse the comma-separated `WEATHER_CITIES` env var into a list of city names."""

    if not raw:
        return ["London"]
    return [c.strip() for c in raw.split(",") if c.strip()]


@dataclass(frozen=True)
class AppConfig:
    """Typed application configuration loaded from environment variables.

    Attributes:
        openweather_api_key: OpenWeatherMap API key. Empty string if unset.
        weather_cities: List of city names to ingest weather for.
        azure_sql_conn_str: Optional Azure SQL connection string. When empty,
            the storage layer falls back to a local SQLite database.
        model_artifacts_dir: Directory where trained model artifacts are written.
        log_level: Logging level as a string (DEBUG, INFO, WARNING, ERROR).
        force_train: When True, retrain even if a recent model artifact exists.
    """

    openweather_api_key: str = field(
        default_factory=lambda: os.getenv("OPENWEATHER_API_KEY", "")
    )
    weather_cities: List[str] = field(
        default_factory=lambda: _parse_cities(os.getenv("WEATHER_CITIES"))
    )
    azure_sql_conn_str: str = field(
        default_factory=lambda: os.getenv("AZURE_SQL_CONN_STR", "")
    )
    model_artifacts_dir: str = field(
        default_factory=lambda: os.getenv("MODEL_ARTIFACTS_DIR", "./artifacts")
    )
    log_level: str = field(
        default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").upper().strip()
    )
    force_train: bool = field(
        default_factory=lambda: os.getenv("FORCE_TRAIN", "false").lower()
        in {"1", "true", "yes", "on"}
    )

    @property
    def has_azure_sql(self) -> bool:
        """Return True when an Azure SQL connection string is configured."""

        return bool(self.azure_sql_conn_str)

    @property
    def sqlite_fallback_url(self) -> str:
        """Return a local SQLite URL used when no Azure SQL connection is set."""

        return f"sqlite:///{(_PROJECT_ROOT / 'weather.db').as_posix()}"


def get_config() -> AppConfig:
    """Build and return a fresh `AppConfig` from the current environment.

    A new instance is built every call so tests can monkeypatch env vars
    between calls if they need to.
    """

    return AppConfig()


__all__ = ["AppConfig", "get_config"]
