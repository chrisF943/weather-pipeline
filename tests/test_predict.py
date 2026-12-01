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


def test_hourly_grid_lines_up_with_feature_rows():
    from modeling.features import build_feature_frame

    now = pd.Timestamp("2026-12-01T19:01:30Z")
    hist = pd.DataFrame(
        {
            "city": "Tokyo",
            "timestamp": pd.date_range(now - pd.Timedelta(hours=48), now, freq="h"),
            "temperature_c": 10.0,
            "humidity_pct": 50.0,
            "pressure_hpa": 1010.0,
            "weather_condition": "Clear",
        }
    )
    # /forecast: 3-hour slots running ~5 days out.
    forecast = [
        {
            "city": "Tokyo",
            "timestamp": (now.floor("3h") + pd.Timedelta(hours=3 * i)).isoformat(),
            "temperature_c": 11.0,
            "humidity_pct": 55.0,
            "pressure_hpa": 1012.0,
            "weather_condition": "Clouds",
        }
        for i in range(1, 41)
    ]
    combined = _build_future_dataframe(hist, forecast)
    start = now.floor("h") + pd.Timedelta(hours=1)

    grid = _make_hourly_grid(combined, hours=24, start=start)
    feats = build_feature_frame(combined)

    assert grid["timestamp"].min() == start
    assert grid["timestamp"].max() == start + pd.Timedelta(hours=23)
    assert feats["timestamp"].isin(grid["timestamp"]).sum() == 24
