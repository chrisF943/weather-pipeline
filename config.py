"""Loads `.env` via python-dotenv, exposes a typed `AppConfig` dataclass."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv


_PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(_PROJECT_ROOT / ".env")
load_dotenv(_PROJECT_ROOT.parent / ".env")


def _get_log_level() -> int:
    raw = os.getenv("LOG_LEVEL", "INFO").upper().strip()
    return getattr(logging, raw, logging.INFO)


# Configure the root logger once, at import time.
logging.basicConfig(
    level=_get_log_level(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def _parse_cities(raw: Optional[str]) -> List[str]:
    if not raw:
        return ["London"]
    return [c.strip() for c in raw.split(",") if c.strip()]


@dataclass(frozen=True)
class AppConfig:
    """Typed config from env vars. Empty `azure_sql_conn_str` -> SQLite fallback."""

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
        return bool(self.azure_sql_conn_str)

    @property
    def sqlite_fallback_url(self) -> str:
        return f"sqlite:///{(_PROJECT_ROOT / 'weather.db').as_posix()}"


def get_config() -> AppConfig:
    """Fresh instance every call so tests can monkeypatch env vars between calls."""

    return AppConfig()


__all__ = ["AppConfig", "get_config"]
