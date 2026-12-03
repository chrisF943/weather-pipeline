"""SQLAlchemy ORM schema for the weather pipeline.

Two tables are defined:
  * `weather_observations` — raw standardized observations.
  * `weather_predictions` — model-generated forecasts.

Each table has a unique constraint on its natural key, so the upsert helpers
can rely on `ON CONFLICT DO UPDATE` (PostgreSQL/SQLite >= 3.24) or
SQLAlchemy's dialect-aware insert builder.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    Integer,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Declarative base class for ORM models."""


class WeatherObservation(Base):
    """A single standardized weather observation.

    Natural key: `(city, timestamp)`.
    """

    __tablename__ = "weather_observations"
    __table_args__ = (
        UniqueConstraint("city", "timestamp", name="uq_observations_city_ts"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    city: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
    temperature_c: Mapped[float] = mapped_column(Float, nullable=False)
    feels_like_c: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    humidity_pct: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    pressure_hpa: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    wind_speed_mps: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    wind_direction_deg: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    weather_condition: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    cloudiness_pct: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    visibility_m: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    anomaly_flag: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    anomaly_reason: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    inserted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return (
            f"<WeatherObservation city={self.city!r} ts={self.timestamp!r} "
            f"T={self.temperature_c}>"
        )


class WeatherPrediction(Base):
    """A model-generated weather prediction for a future timestamp.

    Natural key: `(city, predicted_for_timestamp, lead_hours)`, so the 6h and
    24h forecasts for the same hour are both kept and scored separately.
    """

    __tablename__ = "weather_predictions"
    __table_args__ = (
        UniqueConstraint(
            "city", "predicted_for_timestamp", "lead_hours",
            name="uq_predictions_city_ts_lead",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    city: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    predicted_for_timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
    predicted_temperature: Mapped[float] = mapped_column(Float, nullable=False)
    # Hours between the observation the forecast was made from and its target.
    # NULL only on rows written before forecasts were horizon-correct.
    lead_hours: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    generated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return (
            f"<WeatherPrediction city={self.city!r} for={self.predicted_for_timestamp!r} "
            f"T={self.predicted_temperature} v={self.model_version}>"
        )


__all__ = ["Base", "WeatherObservation", "WeatherPrediction"]
