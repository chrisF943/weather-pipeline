"""OpenWeatherMap client for two endpoints, with tenacity retries on 429/5xx:
  - /data/2.5/weather   — current observation
  - /data/2.5/forecast  — 5-day forecast at 3-hour cadence

Free tier gives 3-hour slots, not hourly; One Call API 3.0 would give true hourly.
The `requests.Session` is injectable so tests can patch HTTP I/O.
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


_BASE_URL = "https://api.openweathermap.org/data/2.5"

# Fields guaranteed on every normalized record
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
    return datetime.fromtimestamp(int(epoch), tz=timezone.utc).isoformat()


class OpenWeatherClient:
    """Client for OpenWeatherMap current + 3-hour forecast APIs."""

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

    def fetch_observations(
        self, cities: Optional[Iterable[str]] = None
    ) -> List[Dict[str, Any]]:
        """Fetch the current (measured) observation for each city.

        Forecast slots are deliberately excluded: this feeds
        `weather_observations`, which is the model's ground truth. Forecasts
        are fetched live at prediction time instead.
        """

        cities = list(cities) if cities is not None else get_config().weather_cities

        all_records: List[Dict[str, Any]] = []
        for city in cities:
            try:
                all_records.extend(self.fetch_current(city))
            except Exception as exc:  # noqa: BLE001 — surface per-city but keep going
                logger.error("Failed to fetch weather for %s: %s", city, exc)

        logger.info(
            "Fetched %d observation(s) across %d cities.", len(all_records), len(cities)
        )
        return all_records

    # ------------------------------------------------------------------
    # Normalization helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _description(payload: Dict[str, Any]) -> str:
        weather_list = payload.get("weather") or []
        if not weather_list:
            return ""
        return str(weather_list[0].get("description") or "")

    def _normalize_current(
        self, city: str, data: Dict[str, Any]
    ) -> Dict[str, Any]:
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


def fetch_observations(cities: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
    """Convenience function: build a client from env config and fetch observations."""

    cfg = get_config()
    client = OpenWeatherClient(api_key=cfg.openweather_api_key)
    return client.fetch_observations(cities)


__all__ = [
    "OpenWeatherClient",
    "OpenWeatherError",
    "fetch_observations",
    "NORMALIZED_FIELDS",
]
