"""Generate next-24h temperature predictions for each configured city.

The OpenWeatherMap `/forecast` endpoint gives 3-hour slots for the next
5 days. We use those 3-hour slots as the "ground-truth" forecast and
linearly interpolate to a 1-hour cadence over the next 24 hours.

Approach:
  1. Pull all available observations + 3-hour forecast slots from the
     OpenWeather client.
  2. Combine into a single DataFrame indexed by timestamp.
  3. Reindex onto a regular 1-hour grid for the next 24 hours, ffill +
     interpolate to fill missing 1-hour buckets.
  4. Build the same feature frame the model was trained on.
  5. Predict with the t24 model (and t6 for the first 6 hours as a
     sanity check); store the 24h-horizon prediction per city.
  6. Upsert into `weather_predictions`.

If no model is on disk, the function raises and the caller can fall back
to `train_models()` first.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import List, Optional

import pandas as pd

from config import get_config
from ingestion.openweather_client import OpenWeatherClient
from modeling.features import build_feature_frame
from modeling.train import load_latest_model
from storage.upsert import upsert_predictions

logger = logging.getLogger(__name__)


FORECAST_HOURS: int = 24


def _build_future_dataframe(
    observations: pd.DataFrame,
    forecast: List[dict],
) -> pd.DataFrame:
    """Combine past observations + 3-hour forecast slots into one DataFrame."""

    obs = observations.copy() if not observations.empty else pd.DataFrame()
    fcst = pd.DataFrame(forecast) if forecast else pd.DataFrame()

    if not obs.empty:
        obs["timestamp"] = pd.to_datetime(obs["timestamp"], utc=True)
    if not fcst.empty:
        fcst["timestamp"] = pd.to_datetime(fcst["timestamp"], utc=True)

    combined = pd.concat([obs, fcst], ignore_index=True, sort=False)
    if combined.empty:
        return combined

    combined = combined.sort_values(["city", "timestamp"]).reset_index(drop=True)
    return combined


def _make_hourly_grid(combined: pd.DataFrame, hours: int = FORECAST_HOURS) -> pd.DataFrame:
    """Reindex each city's series onto a regular 1-hour grid and interpolate.

    The grid covers the next `hours` hours starting from the latest
    observation/forecast timestamp per city, rounded up to the next hour.
    """

    if combined.empty:
        return combined

    pieces: List[pd.DataFrame] = []
    for city, group in combined.groupby("city", sort=False):
        g = group.sort_values("timestamp").set_index("timestamp")
        latest = g.index.max()
        start = (latest + pd.Timedelta(hours=1)).floor("h")
        end = start + pd.Timedelta(hours=hours - 1)
        grid = pd.date_range(start=start, end=end, freq="h", tz="UTC")
        reindexed = g.reindex(g.index.union(grid))
        # forward fill then interpolate (linear) for numeric cols
        numeric_cols = [
            c for c in reindexed.columns
            if c not in {"city", "weather_condition", "anomaly_flag", "anomaly_reason"}
            and pd.api.types.is_numeric_dtype(reindexed[c])
        ]
        reindexed[numeric_cols] = (
            reindexed[numeric_cols].ffill().interpolate(method="linear", limit_direction="both")
        )
        reindexed["weather_condition"] = reindexed["weather_condition"].ffill()
        reindexed["city"] = city
        # Keep only the future hourly grid rows
        future = reindexed.loc[grid].reset_index().rename(columns={"index": "timestamp"})
        pieces.append(future)

    return pd.concat(pieces, ignore_index=True)


def _align_features(features: pd.DataFrame, model) -> pd.DataFrame:
    """Reindex the feature frame to match what the model expects."""

    if hasattr(model, "feature_names_in_"):
        cols = list(model.feature_names_in_)
    else:
        cols = [
            c for c in features.columns
            if c not in {"city", "timestamp", "weather_condition"}
            and not c.startswith("target_")
        ]
    return features.reindex(columns=cols, fill_value=0.0)


def predict_next_24h(
    cities: Optional[List[str]] = None,
    artifacts_dir: Optional[str] = None,
) -> pd.DataFrame:
    """Predict the next 24 hours of temperature for each city.

    Returns a DataFrame with columns:
        `city, predicted_for_timestamp, predicted_temperature,
         model_version, generated_at`.
    Also writes the predictions to the DB via `upsert_predictions`.
    """

    cfg = get_config()
    base_dir = artifacts_dir or cfg.model_artifacts_dir
    model_t6, model_t24, artifacts = load_latest_model(base_dir)
    if model_t24 is None:
        raise FileNotFoundError(
            f"No trained t24 model found in {base_dir}. Run `train_models()` first."
        )

    if cities is None:
        cities = cfg.weather_cities

    # Pull a fresh forecast (the 3-hour slots) plus a current observation
    # for context. We reuse the OpenWeather client for the live data.
    client = OpenWeatherClient(api_key=cfg.openweather_api_key)
    all_records: List[dict] = []
    for city in cities:
        try:
            all_records.extend(client.fetch_current(city))
            all_records.extend(client.fetch_forecast(city))
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to fetch live data for %s: %s", city, exc)

    # Pull historical observations from the DB to use as additional context.
    from storage.db import session_scope
    from storage.schema import WeatherObservation

    with session_scope() as session:
        history = session.query(WeatherObservation).all()
    hist_records = [
        {
            "timestamp": r.timestamp,
            "city": r.city,
            "temperature_c": r.temperature_c,
            "feels_like_c": r.feels_like_c,
            "humidity_pct": r.humidity_pct,
            "pressure_hpa": r.pressure_hpa,
            "wind_speed_mps": r.wind_speed_mps,
            "wind_direction_deg": r.wind_direction_deg,
            "weather_condition": r.weather_condition,
            "cloudiness_pct": r.cloudiness_pct,
            "visibility_m": r.visibility_m,
            "anomaly_flag": r.anomaly_flag,
            "anomaly_reason": r.anomaly_reason,
        }
        for r in history
    ]

    hist_df = pd.DataFrame(hist_records) if hist_records else pd.DataFrame()

    combined = _build_future_dataframe(hist_df, all_records if all_records else [])
    future_hourly = _make_hourly_grid(combined, hours=FORECAST_HOURS)
    if future_hourly.empty:
        logger.warning("No future hourly data could be constructed; nothing to predict.")
        return pd.DataFrame(
            columns=[
                "city",
                "predicted_for_timestamp",
                "predicted_temperature",
                "model_version",
                "generated_at",
            ]
        )

    # Build features for the union of history + future, then predict only
    # on the future grid.
    feats = build_feature_frame(combined)
    if feats.empty:
        logger.warning("Feature frame is empty; nothing to predict.")
        return pd.DataFrame(
            columns=[
                "city",
                "predicted_for_timestamp",
                "predicted_temperature",
                "model_version",
                "generated_at",
            ]
        )

    # Merge in the future-hourly temperature feature so lag/rolling
    # calculations on the boundary are well defined.
    feat_subset = feats[feats["timestamp"].isin(future_hourly["timestamp"])].copy()
    if feat_subset.empty:
        # The future timestamps may not align with the regular hourly index
        # in `feats`; merge on the closest available.
        feat_subset = feats.copy()
    feat_subset = feat_subset.sort_values(["city", "timestamp"]).reset_index(drop=True)

    # Align the feature columns to what the model was trained on
    X_future = _align_features(feat_subset, model_t24)
    X_future = X_future.ffill().fillna(0.0)

    preds = model_t24.predict(X_future)
    feat_subset["predicted_temperature"] = preds

    # Optionally also include the t6 prediction as a sanity reference
    if model_t6 is not None:
        X6 = _align_features(feat_subset.drop(columns=["predicted_temperature"], errors="ignore"), model_t6)
        X6 = X6.ffill().fillna(0.0)
        feat_subset["predicted_temperature_t6"] = model_t6.predict(X6)

    model_version = artifacts.model_version if artifacts else "unknown"
    generated_at = datetime.now(timezone.utc)

    out = feat_subset[["city", "timestamp", "predicted_temperature"]].copy()
    out = out.rename(columns={"timestamp": "predicted_for_timestamp"})
    out["model_version"] = model_version
    out["generated_at"] = generated_at

    # Restrict to the next 24h window
    horizon_start = generated_at.replace(minute=0, second=0, microsecond=0)
    horizon_end = horizon_start + timedelta(hours=FORECAST_HOURS)
    out["predicted_for_timestamp"] = pd.to_datetime(
        out["predicted_for_timestamp"], utc=True
    )
    out = out[
        (out["predicted_for_timestamp"] >= horizon_start)
        & (out["predicted_for_timestamp"] <= horizon_end)
    ]
    out = out.drop_duplicates(subset=["city", "predicted_for_timestamp"], keep="last")
    out = out.sort_values(["city", "predicted_for_timestamp"]).reset_index(drop=True)

    # Persist
    n = upsert_predictions(out)
    logger.info("Wrote %d prediction row(s) covering next %dh.", n, FORECAST_HOURS)
    return out


__all__ = [
    "FORECAST_HOURS",
    "predict_next_24h",
]
