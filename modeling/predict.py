"""Forecast temperature from the latest measured observations.

Each trained model maps the feature row for hour t to the temperature at
t + horizon (see `build_targets`). So a forecast is made from each city's
latest observed hour and stamped at that hour + horizon: one 6h and one 24h
forecast per city per run.

Inputs are measured readings from the database only. OpenWeather's own
forecast is deliberately not fed in: earlier versions built future feature
rows from it, and the model just echoed it back.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from config import get_config
from modeling.features import build_feature_frame
from modeling.train import _load_observations_from_db, load_latest_model
from storage.upsert import upsert_predictions

logger = logging.getLogger(__name__)

# A city whose latest reading is older than this is skipped rather than
# forecast from stale conditions. Matches the feature layer's gap bridging.
MAX_STALENESS = pd.Timedelta(hours=3)

COLUMNS = [
    "city",
    "predicted_for_timestamp",
    "predicted_temperature",
    "lead_hours",
    "model_version",
    "generated_at",
]


def make_forecasts(artifacts_dir: Optional[str] = None) -> pd.DataFrame:
    """Forecast each city 6h and 24h ahead and upsert into `weather_predictions`.

    Raises FileNotFoundError when no trained model exists yet.
    """

    cfg = get_config()
    model_t6, model_t24, artifacts = load_latest_model(artifacts_dir or cfg.model_artifacts_dir)
    if model_t24 is None:
        raise FileNotFoundError("No trained model found. Run `train_models()` first.")

    obs = _load_observations_from_db()
    if obs.empty:
        return pd.DataFrame(columns=COLUMNS)

    feats = build_feature_frame(obs)
    latest = feats.dropna(subset=["temperature_c"]).groupby("city").tail(1)
    now = pd.Timestamp.now(tz="UTC")
    stale = latest["timestamp"] < now - MAX_STALENESS
    for city in latest.loc[stale, "city"]:
        logger.warning("Skipping %s: latest observation is older than %s.", city, MAX_STALENESS)
    latest = latest[~stale]

    model_version = artifacts.model_version if artifacts else "unknown"
    generated_at = datetime.now(timezone.utc)
    rows = []
    for lead, model in ((6, model_t6), (24, model_t24)):
        if model is None or latest.empty:
            continue
        X = latest[list(model.feature_names_in_)]
        # GradientBoostingRegressor can't take NaN; a row missing a lag (data
        # gap longer than the feature layer bridges) is skipped, not guessed.
        usable = X.notna().all(axis=1)
        if not usable.any():
            continue
        for (_, row), pred in zip(latest[usable].iterrows(), model.predict(X[usable])):
            rows.append(
                {
                    "city": row["city"],
                    "predicted_for_timestamp": row["timestamp"] + pd.Timedelta(hours=lead),
                    "predicted_temperature": float(pred),
                    "lead_hours": lead,
                    "model_version": model_version,
                    "generated_at": generated_at,
                }
            )

    out = pd.DataFrame(rows, columns=COLUMNS)
    n = upsert_predictions(out)
    logger.info("Wrote %d forecast row(s) (6h and 24h ahead).", n)
    return out


__all__ = ["make_forecasts"]
