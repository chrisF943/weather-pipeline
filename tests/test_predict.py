import pandas as pd

from modeling.predict import _build_future_dataframe, _make_hourly_grid


def test_live_observation_already_in_db_does_not_break_hourly_grid():
    row = {
        "city": "Tokyo",
        "timestamp": "2026-12-01T19:01:30+00:00",
        "temperature_c": 10.0,
        "humidity_pct": 50.0,
        "pressure_hpa": 1010.0,
        "weather_condition": "Clear",
    }
    hist = pd.DataFrame([{**row, "timestamp": "2026-12-01T18:01:30+00:00"}, row])
    live = [row, {**row, "timestamp": "2026-12-01T21:00:00+00:00", "temperature_c": 12.0}]

    combined = _build_future_dataframe(hist, live)

    assert not combined.duplicated(subset=["city", "timestamp"]).any()
    assert len(_make_hourly_grid(combined, hours=24)) == 24
