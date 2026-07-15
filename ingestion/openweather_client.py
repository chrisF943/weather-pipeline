"""Thin REST client for the OpenWeatherMap Current + 3-hour forecast APIs.

Uses `requests` (not the `pyowm` SDK) and exposes a single `requests.Session`
so tests can monkey-patch / replace it. Failures and 429 rate limits are
handled with retries via `tenacity`.

Two endpoints are consumed:
  - /data/2.5/weather       — current "now" observation
  - /data/2.5/forecast      — 5-day forecast at 3-hour cadence

A normalized list of dicts is returned. The 3-hour forecast is intentional;
the public One Call API 3.0 would be required for true hourly data, but the
free tier ships with this 3-hour endpoint.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

import requests
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from config import get_config

logger = logging.getLogger(__name__)


# Base URL for OpenWeatherMap REST API
_BASE_URL = "https://api.openweathermap.org/data/2.5"

# Columns we guarantee on every record
NORMALIZED_FIELDS = (
    "timestamp",
    "city",
    "temperature_c",
    "feels_like_c",
    "humidity_pct",
    "pressure_hpa",
    "wind_speed_mps",
    "wind_direction_deg",
    "weather_condition",
    "cloudiness_pct",
    "visibility_m",
)


class OpenWeatherError(RuntimeError):
    """Raised when the OpenWeatherMap API call fails after all retries."""


def _kelvin_to_celsius(value: Optional[float]) -> Optional[float]:
    """Defensively convert Kelvin → Celsius if the value looks like Kelvin (>200)."""

    if value is None:
        return None
    if value > 200:  # anything hotter than 200 °C is almost certainly Kelvin
        return value - 273.15
    return value


def _epoch_to_utc_iso(epoch: int) -> str:
    """Convert a Unix epoch (seconds) to a UTC ISO 8601 string."""

    return datetime.fromtimestamp(int(epoch), tz=timezone.utc).isoformat()


class OpenWeatherClient:
    """Client for OpenWeatherMap Current + 3-hour forecast APIs.

    Attributes:
        api_key: OpenWeatherMap API key.
        session: An injectable `requests.Session` (lets tests patch HTTP I/O).
        timeout: HTTP timeout in seconds.
    """

    def __init__(
        self,
        api_key: str,
        session: Optional[requests.Session] = None,
        timeout: float = 10.0,
    ) -> None:
        if not api_key:
            logger.warning(
                "OpenWeatherClient initialized without an API key; calls will fail."
            )
        self.api_key: str = api_key
        self.session: requests.Session = session or requests.Session()
        self.timeout: float = timeout

    # ------------------------------------------------------------------
    # Internal HTTP helpers (retry on transient failure / 429)
    # ------------------------------------------------------------------
    @retry(
        retry=retry_if_exception_type(
            (requests.ConnectionError, requests.Timeout, requests.HTTPError)
        ),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    )
    def _get(self, path: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Issue a GET against the OpenWeatherMap API with retries."""

        url = f"{_BASE_URL}{path}"
        params = {**params, "appid": self.api_key, "units": "metric"}
        logger.debug("GET %s params=%s", url, {k: v for k, v in params.items() if k != "appid"})

        response = self.session.get(url, params=params, timeout=self.timeout)

        if response.status_code == 429:
            # Rate-limited — surface as HTTPError so tenacity retries.
            logger.warning("OpenWeather rate limit hit (429); retrying.")
            raise requests.HTTPError("rate limited", response=response)

        if response.status_code >= 500:
            raise requests.HTTPError(
                f"server error {response.status_code}", response=response
            )

        if response.status_code >= 400:
            # Client error — do not retry
            raise OpenWeatherError(
                f"OpenWeather API {path} returned {response.status_code}: {response.text[:200]}"
            )

        return response.json()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def fetch_current(self, city: str) -> List[Dict[str, Any]]:
        """Fetch a single current observation for `city`.

        Returns a list with exactly one normalized record.
        """

        data = self._get("/weather", {"q": city})
        return [self._normalize_current(city, data)]

    def fetch_forecast(self, city: str) -> List[Dict[str, Any]]:
        """Fetch the 5-day / 3-hour forecast for `city`.

        Returns one normalized record per 3-hour slot.
        """

        data = self._get("/forecast", {"q": city})
        records: List[Dict[str, Any]] = []
        for entry in data.get("list", []):
            records.append(self._normalize_forecast_entry(city, entry))
        return records

    def fetch_all(self, cities: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
        """Fetch both current + 3-hour forecast for each city.

        Returns a single combined list of normalized records.
        """

        cfg = get_config()
        if cities is None:
            cities = cfg.weather_cities

        all_records: List[Dict[str, Any]] = []
        for city in cities:
            try:
                all_records.extend(self.fetch_current(city))
                all_records.extend(self.fetch_forecast(city))
            except Exception as exc:  # noqa: BLE001 — surface per-city but keep going
                logger.error("Failed to fetch weather for %s: %s", city, exc)

        logger.info(
            "Fetched %d weather records across %d cities.",
            len(all_records),
            len(list(cities)) if cities is not None else len(cfg.weather_cities),
        )
        return all_records

    # ------------------------------------------------------------------
    # Normalization helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _description(payload: Dict[str, Any]) -> str:
        """Extract a human-readable description from a payload's `weather[0]`."""

        weather_list = payload.get("weather") or []
        if not weather_list:
            return ""
        return str(weather_list[0].get("description") or "")

    def _normalize_current(
        self, city: str, data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Normalize a `/weather` response into our standard schema."""

        main = data.get("main") or {}
        wind = data.get("wind") or {}
        clouds = data.get("clouds") or {}
        return {
            "timestamp": _epoch_to_utc_iso(int(data["dt"])),
            "city": city,
            "temperature_c": _kelvin_to_celsius(main.get("temp")),
            "feels_like_c": _kelvin_to_celsius(main.get("feels_like")),
            "humidity_pct": main.get("humidity"),
            "pressure_hpa": main.get("pressure"),
            "wind_speed_mps": wind.get("speed"),
            "wind_direction_deg": wind.get("deg"),
            "weather_condition": self._description(data),
            "cloudiness_pct": clouds.get("all"),
            "visibility_m": data.get("visibility"),
        }

    def _normalize_forecast_entry(
        self, city: str, entry: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Normalize one 3-hour forecast entry into our standard schema."""

        main = entry.get("main") or {}
        wind = entry.get("wind") or {}
        clouds = entry.get("clouds") or {}
        return {
            "timestamp": _epoch_to_utc_iso(int(entry["dt"])),
            "city": city,
            "temperature_c": _kelvin_to_celsius(main.get("temp")),
            "feels_like_c": _kelvin_to_celsius(main.get("feels_like")),
            "humidity_pct": main.get("humidity"),
            "pressure_hpa": main.get("pressure"),
            "wind_speed_mps": wind.get("speed"),
            "wind_direction_deg": wind.get("deg"),
            "weather_condition": self._description(entry),
            "cloudiness_pct": clouds.get("all"),
            "visibility_m": entry.get("visibility"),
        }


def fetch_all(cities: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
    """Convenience function: build a client from env config and fetch all data."""

    cfg = get_config()
    client = OpenWeatherClient(api_key=cfg.openweather_api_key)
    return client.fetch_all(cities)


__all__ = [
    "OpenWeatherClient",
    "OpenWeatherError",
    "fetch_all",
    "NORMALIZED_FIELDS",
]
