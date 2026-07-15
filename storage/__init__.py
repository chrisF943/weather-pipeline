"""Storage layer for the weather pipeline.

Provides SQLAlchemy ORM models, engine factory with Azure-SQL-to-SQLite
fallback, and dialect-aware upsert helpers.
"""

from storage.db import get_engine, init_db, session_scope
from storage.schema import Base, WeatherObservation, WeatherPrediction
from storage.upsert import upsert_observations, upsert_predictions

__all__ = [
    "Base",
    "WeatherObservation",
    "WeatherPrediction",
    "get_engine",
    "init_db",
    "session_scope",
    "upsert_observations",
    "upsert_predictions",
]
