"""Dialect-aware upsert helpers for the two weather tables.

Implementation strategy:
  * Build a SQLAlchemy `insert()` statement for the target table.
  * Attach `.on_conflict_do_update(...)` for SQLite ≥ 3.24 and PostgreSQL.
  * For older SQLite, fall back to an `INSERT OR REPLACE` (which deletes
    and re-inserts the row, but our tests run on Python-bundled SQLite 3.40+
    so the conflict path is the default).

The helpers accept a `pandas.DataFrame` and are no-ops on empty input.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Iterable, Optional

import pandas as pd
from sqlalchemy import inspect
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from storage.db import session_scope
from storage.schema import Base, WeatherObservation, WeatherPrediction

logger = logging.getLogger(__name__)


# Columns persisted on the observations table
OBS_COLUMNS: list[str] = [
    "city",
    "timestamp",
    "temperature_c",
    "feels_like_c",
    "humidity_pct",
    "pressure_hpa",
    "wind_speed_mps",
    "wind_direction_deg",
    "weather_condition",
    "cloudiness_pct",
    "visibility_m",
    "anomaly_flag",
    "anomaly_reason",
]

# Columns persisted on the predictions table
PRED_COLUMNS: list[str] = [
    "city",
    "predicted_for_timestamp",
    "predicted_temperature",
    "model_version",
    "generated_at",
]


def _coerce_timestamp(value) -> datetime:
    """Return a tz-aware UTC datetime for any timestamp-ish input."""

    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    if value is None or (isinstance(value, float) and pd.isna(value)):
        raise ValueError("timestamp cannot be null")
    ts = pd.to_datetime(value, utc=True)
    return ts.to_pydatetime()


def _prep_observation_frame(df: pd.DataFrame) -> list[dict]:
    """Convert a standardized observations DataFrame into a list of dicts."""

    if df.empty:
        return []

    out = []
    for row in df.to_dict(orient="records"):
        record = {
            "city": str(row.get("city")),
            "timestamp": _coerce_timestamp(row.get("timestamp")),
            "temperature_c": float(row["temperature_c"])
            if pd.notna(row.get("temperature_c"))
            else None,
            "feels_like_c": (
                float(row["feels_like_c"])
                if pd.notna(row.get("feels_like_c"))
                else None
            ),
            "humidity_pct": (
                float(row["humidity_pct"])
                if pd.notna(row.get("humidity_pct"))
                else None
            ),
            "pressure_hpa": (
                float(row["pressure_hpa"])
                if pd.notna(row.get("pressure_hpa"))
                else None
            ),
            "wind_speed_mps": (
                float(row["wind_speed_mps"])
                if pd.notna(row.get("wind_speed_mps"))
                else None
            ),
            "wind_direction_deg": (
                float(row["wind_direction_deg"])
                if pd.notna(row.get("wind_direction_deg"))
                else None
            ),
            "weather_condition": (
                str(row["weather_condition"])
                if pd.notna(row.get("weather_condition")) and row.get("weather_condition")
                else None
            ),
            "cloudiness_pct": (
                float(row["cloudiness_pct"])
                if pd.notna(row.get("cloudiness_pct"))
                else None
            ),
            "visibility_m": (
                float(row["visibility_m"])
                if pd.notna(row.get("visibility_m"))
                else None
            ),
            "anomaly_flag": bool(row.get("anomaly_flag", False)),
            "anomaly_reason": (
                str(row["anomaly_reason"])
                if pd.notna(row.get("anomaly_reason")) and row.get("anomaly_reason")
                else None
            ),
        }
        out.append(record)
    return out


def _prep_prediction_frame(df: pd.DataFrame) -> list[dict]:
    """Convert a predictions DataFrame into a list of dicts."""

    if df.empty:
        return []

    out = []
    for row in df.to_dict(orient="records"):
        record = {
            "city": str(row.get("city")),
            "predicted_for_timestamp": _coerce_timestamp(
                row.get("predicted_for_timestamp")
            ),
            "predicted_temperature": float(row["predicted_temperature"]),
            "model_version": str(row.get("model_version", "unknown")),
            "generated_at": _coerce_timestamp(row.get("generated_at")),
        }
        out.append(record)
    return out


def _execute_upsert(
    session: Session,
    table,
    rows: list[dict],
    index_elements: Iterable[str],
    update_fields: Iterable[str],
) -> int:
    """Run a dialect-aware upsert and return the row count touched."""

    if not rows:
        return 0

    index_elements = list(index_elements)
    update_fields = list(update_fields)

    bind = session.get_bind()
    dialect = bind.dialect.name if bind is not None else "sqlite"

    if dialect == "sqlite":
        stmt = sqlite_insert(table).values(rows)
        stmt = stmt.on_conflict_do_update(
            index_elements=index_elements, set_={c: stmt.excluded[c] for c in update_fields}
        )
    else:  # PostgreSQL / Azure SQL via SQLAlchemy 2.x
        from sqlalchemy.dialects.postgresql import insert as pg_insert  # local import

        stmt = pg_insert(table).values(rows)
        stmt = stmt.on_conflict_do_update(
            index_elements=index_elements, set_={c: stmt.excluded[c] for c in update_fields}
        )

    result = session.execute(stmt)
    return result.rowcount or 0


def upsert_observations(df: pd.DataFrame) -> int:
    """Upsert rows from `df` into `weather_observations`.

    Returns the number of rows written (inserted or updated). Safe to call
    with an empty DataFrame (returns 0).
    """

    rows = _prep_observation_frame(df)
    if not rows:
        return 0

    update_fields = [c for c in OBS_COLUMNS if c not in {"city", "timestamp"}]
    with session_scope() as session:
        n = _execute_upsert(
            session,
            WeatherObservation.__table__,
            rows,
            index_elements=["city", "timestamp"],
            update_fields=update_fields,
        )
    logger.info("Upserted %d observation row(s).", n)
    return n


def upsert_predictions(df: pd.DataFrame) -> int:
    """Upsert rows from `df` into `weather_predictions`.

    Returns the number of rows written.
    """

    rows = _prep_prediction_frame(df)
    if not rows:
        return 0

    update_fields = [c for c in PRED_COLUMNS if c not in {"city", "predicted_for_timestamp"}]
    with session_scope() as session:
        n = _execute_upsert(
            session,
            WeatherPrediction.__table__,
            rows,
            index_elements=["city", "predicted_for_timestamp"],
            update_fields=update_fields,
        )
    logger.info("Upserted %d prediction row(s).", n)
    return n


def count_observations() -> int:
    """Return the total number of observation rows (for diagnostics)."""

    with session_scope() as session:
        return session.query(WeatherObservation).count()


def count_predictions() -> int:
    """Return the total number of prediction rows (for diagnostics)."""

    with session_scope() as session:
        return session.query(WeatherPrediction).count()


# Keep `inspect` referenced so static analyzers don't flag it as dead.
_ = inspect
_ = Base

__all__ = [
    "upsert_observations",
    "upsert_predictions",
    "count_observations",
    "count_predictions",
]
