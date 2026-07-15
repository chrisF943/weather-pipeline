"""Tests for the OpenWeatherMap REST client.

The two REST endpoints are mocked using the `responses` library, so the
tests do NOT require an API key or network access.
"""

from __future__ import annotations

import pytest
import requests
import responses

from ingestion.openweather_client import (
    NORMALIZED_FIELDS,
    OpenWeatherClient,
    OpenWeatherError,
)

CURRENT_URL = "https://api.openweathermap.org/data/2.5/weather"
FORECAST_URL = "https://api.openweathermap.org/data/2.5/forecast"


@responses.activate
def test_fetch_current_returns_normalized_schema(openweather_current_payload):
    """`fetch_current` returns a single record with the canonical fields."""

    responses.add(
        responses.GET,
        CURRENT_URL,
        json=openweather_current_payload,
        status=200,
    )

    client = OpenWeatherClient(api_key="DUMMY")
    out = client.fetch_current("London")
    assert len(out) == 1
    record = out[0]
    for field in NORMALIZED_FIELDS:
        assert field in record, f"missing field {field}"
    # Defensive Kelvin conversion: 288.15 K -> ~15 C
    assert record["temperature_c"] == pytest.approx(15.0, rel=1e-3)
    assert record["city"] == "London"
    assert record["weather_condition"] == "clear sky"


@responses.activate
def test_fetch_forecast_returns_one_record_per_3h_slot(openweather_forecast_payload):
    """`fetch_forecast` returns one record per 3-hour entry."""

    responses.add(
        responses.GET,
        FORECAST_URL,
        json=openweather_forecast_payload,
        status=200,
    )

    client = OpenWeatherClient(api_key="DUMMY")
    out = client.fetch_forecast("London")
    assert len(out) == len(openweather_forecast_payload["list"])
    for record in out:
        for field in NORMALIZED_FIELDS:
            assert field in record


@responses.activate
def test_fetch_all_combines_current_and_forecast(
    openweather_current_payload, openweather_forecast_payload
):
    """`fetch_all` returns current + 3h forecast for each requested city."""

    responses.add(responses.GET, CURRENT_URL, json=openweather_current_payload, status=200)
    responses.add(responses.GET, FORECAST_URL, json=openweather_forecast_payload, status=200)

    client = OpenWeatherClient(api_key="DUMMY")
    out = client.fetch_all(["London"])
    assert len(out) == 1 + len(openweather_forecast_payload["list"])


@responses.activate
def test_http_error_is_surfaced():
    """4xx errors raise `OpenWeatherError`."""

    responses.add(
        responses.GET,
        CURRENT_URL,
        json={"message": "city not found"},
        status=404,
    )
    client = OpenWeatherClient(api_key="DUMMY")
    with pytest.raises(OpenWeatherError):
        client.fetch_current("Atlantis")


@responses.activate
def test_session_is_injectable(openweather_current_payload):
    """`OpenWeatherClient` honors an injected `requests.Session`."""

    responses.add(responses.GET, CURRENT_URL, json=openweather_current_payload, status=200)

    sess = requests.Session()
    client = OpenWeatherClient(api_key="DUMMY", session=sess)
    assert client.session is sess
    out = client.fetch_current("London")
    assert len(out) == 1
