"""Ingestion layer for the weather pipeline.

Provides a thin client for the OpenWeatherMap REST API that returns
normalized records consumed by the processing layer.
"""

from ingestion.openweather_client import OpenWeatherClient, fetch_observations

__all__ = ["OpenWeatherClient", "fetch_observations"]
