"""Training of GradientBoostingRegressor models for weather forecasting.

We train two separate models — one for the 6-hour horizon and one for the
24-hour horizon — using the lag/rolling/calendar features from
`modeling.features`. The split is chronological (last 20% = validation),
never random, to mimic production use.

Why GradientBoostingRegressor (GBR)?
  * It handles non-linear interactions between lag/rolling features and
    calendar features without manual feature engineering.
  * It is robust to feature scale and to mild non-stationarity.
  * The dataset is small (per-city, hourly), so GBR trains in seconds and
    avoids the operational overhead of deep learning or ARIMA's strict
    stationarity / differencing requirements.
  * scikit-learn's implementation is stable, well-tested, and trivially
    serializable via joblib.

The trained estimators + a metrics.json are written under
`MODEL_ARTIFACTS_DIR` with a timestamped version tag.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import get_config
from modeling.features import build_feature_frame, build_targets
from storage.db import session_scope
from storage.schema import WeatherObservation

logger = logging.getLogger(__name__)


# Sensible defaults for both horizons.
GBR_DEFAULTS: Dict[str, Any] = {
    "n_estimators": 200,
    "max_depth": 4,
    "learning_rate": 0.05,
    "random_state": 42,
}

TARGET_HORIZONS: Tuple[int, ...] = (6, 24)
TRAIN_FRACTION: float = 0.8
MIN_ROWS_TO_TRAIN: int = 50
MODEL_FRESH_HOURS: int = 24

# Features used to train. Anything starting with `target_` is excluded.
EXCLUDE_PREFIXES: Tuple[str, ...] = ("target_",)
EXCLUDE_COLUMNS: Tuple[str, ...] = (
    "city",
    "timestamp",
    "weather_condition",
    "anomaly_flag",
    "anomaly_reason",
)


@dataclass(frozen=True)
class ModelArtifacts:
    """Filesystem paths to a trained model pair."""

    model_dir: Path
    model_t6_path: Path
    model_t24_path: Path
    metrics_path: Path
    model_version: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "model_dir": str(self.model_dir),
            "model_t6_path": str(self.model_t6_path),
            "model_t24_path": str(self.model_t24_path),
            "metrics_path": str(self.metrics_path),
            "model_version": self.model_version,
        }


def _version_tag(now: Optional[datetime] = None) -> str:
    """Return a YYYYMMDD_HHMMSS version tag for the current run."""

    stamp = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    return stamp.strftime("%Y%m%d_%H%M%S")


def _load_observations_from_db() -> pd.DataFrame:
    """Load all standardized observations from the DB into a DataFrame."""

    with session_scope() as session:
        rows = session.query(WeatherObservation).all()
    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(
        [
            {
                "city": r.city,
                "timestamp": r.timestamp,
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
            for r in rows
        ]
    )
    return df


def _feature_target_split(
    feature_df: pd.DataFrame,
    target_col: str,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Split a feature frame into X and y, dropping excluded columns."""

    drop_cols = [c for c in EXCLUDE_COLUMNS if c in feature_df.columns]
    drop_cols += [
        c for c in feature_df.columns if any(c.startswith(p) for p in EXCLUDE_PREFIXES)
    ]
    drop_cols = list(dict.fromkeys(drop_cols))

    X = feature_df.drop(columns=drop_cols + [target_col], errors="ignore")
    y = feature_df[target_col]
    return X, y


def _train_and_evaluate(
    feats: pd.DataFrame, horizon: int
) -> Tuple[GradientBoostingRegressor, Dict[str, float]]:
    """Train one GBR on the chronological train split and return (model, metrics).

    The model returned is the one evaluated on the validation split (so
    metrics are an honest out-of-sample estimate). The full-data refit
    used for serialization is performed separately.
    """

    target_col = f"target_t{horizon}"
    train_df, val_df = _chronological_split(feats, TRAIN_FRACTION)
    # Drop rows where any *feature or target* is NaN (lag features are NaN
    # for the first `lag` rows, etc.) — GBR does not handle NaN natively.
    # We restrict the dropna to the columns we will actually use so that
    # metadata like `anomaly_reason` does not erase the entire split.
    feature_cols = [c for c in feats.columns if c not in EXCLUDE_COLUMNS]
    train_df = train_df.dropna(subset=feature_cols).reset_index(drop=True)
    val_df = val_df.dropna(subset=feature_cols).reset_index(drop=True)
    if len(train_df) < 10 or len(val_df) < 1:
        raise ValueError(
            f"Not enough data to train horizon h={horizon}: "
            f"train={len(train_df)}, val={len(val_df)}"
        )

    X_train, y_train = _feature_target_split(train_df, target_col)
    X_val, y_val = _feature_target_split(val_df, target_col)
    # Align columns (in case val has different columns after NaN drop)
    X_val = X_val.reindex(columns=X_train.columns)

    model = GradientBoostingRegressor(**GBR_DEFAULTS)
    model.fit(X_train, y_train)
    preds = model.predict(X_val)

    metrics = {
        "mae": float(mean_absolute_error(y_val, preds)),
        "rmse": float(np.sqrt(mean_squared_error(y_val, preds))),
        "r2": float(r2_score(y_val, preds)),
    }
    return model, metrics


def _refit_full(feats: pd.DataFrame, horizon: int) -> GradientBoostingRegressor:
    """Refit a GBR on ALL rows for the saved artifact.

    The validation-split model is used to report metrics; the full-data
    refit is what gets serialized. This gives the deployed model the
    maximum signal at the cost of an in-sample score.
    """

    target_col = f"target_t{horizon}"
    feature_cols = [c for c in feats.columns if c not in EXCLUDE_COLUMNS]
    feats = feats.dropna(subset=feature_cols).reset_index(drop=True)
    X, y = _feature_target_split(feats, target_col)
    model = GradientBoostingRegressor(**GBR_DEFAULTS)
    model.fit(X, y)
    return model


def _chronological_split(
    df: pd.DataFrame, train_fraction: float = TRAIN_FRACTION
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split a DataFrame sorted by timestamp into (train, val) chronologically."""

    df = df.sort_values("timestamp").reset_index(drop=True)
    cut = max(1, int(len(df) * train_fraction))
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()


def _ensure_artifact_dir(path: Path) -> Path:
    """Create the artifact dir if needed and return it."""

    path.mkdir(parents=True, exist_ok=True)
    return path


def is_model_fresh(artifacts_dir: str, max_age_hours: int = MODEL_FRESH_HOURS) -> bool:
    """Return True if a recent model pair (younger than `max_age_hours`) exists.

    Looks for the most recent `model_t6_*.joblib` file in the directory.
    """

    base = Path(artifacts_dir)
    if not base.exists():
        return False
    candidates = sorted(base.glob("model_t6_*.joblib"), reverse=True)
    if not candidates:
        return False
    newest = candidates[0]
    age = datetime.now(timezone.utc) - datetime.fromtimestamp(
        newest.stat().st_mtime, tz=timezone.utc
    )
    return age.total_seconds() <= max_age_hours * 3600


def load_latest_model(
    artifacts_dir: str,
) -> Tuple[
    Optional[GradientBoostingRegressor],
    Optional[GradientBoostingRegressor],
    Optional[ModelArtifacts],
]:
    """Load the most recent model pair from disk.

    Returns `(model_t6, model_t24, artifacts)`. If no model files exist,
    returns `(None, None, None)`.
    """

    base = Path(artifacts_dir)
    if not base.exists():
        return None, None, None

    t6_files = sorted(base.glob("model_t6_*.joblib"), reverse=True)
    if not t6_files:
        return None, None, None
    t6_path = t6_files[0]
    version = t6_path.stem.removeprefix("model_t6_")
    t24_path = base / f"model_t24_{version}.joblib"
    metrics_path = base / f"metrics_{version}.json"
    if not t24_path.exists():
        logger.warning("Found %s but no matching model_t24; treating as missing.", t6_path)
        return None, None, None

    model_t6 = joblib.load(t6_path)
    model_t24 = joblib.load(t24_path)
    artifacts = ModelArtifacts(
        model_dir=base,
        model_t6_path=t6_path,
        model_t24_path=t24_path,
        metrics_path=metrics_path if metrics_path.exists() else base / "metrics.json",
        model_version=version,
    )
    return model_t6, model_t24, artifacts


def train_models(
    artifacts_dir: Optional[str] = None,
    force: bool = False,
) -> Tuple[Dict[int, Dict[str, float]], ModelArtifacts]:
    """Train the 6h and 24h GBR models from DB observations.

    Args:
        artifacts_dir: Directory to write artifacts to. Defaults to
            `MODEL_ARTIFACTS_DIR` from config.
        force: Retrain even if a fresh model already exists.

    Returns:
        A tuple `(metrics_by_horizon, artifacts)`. `metrics_by_horizon` is
        a dict `{6: {mae, rmse, r2}, 24: {...}}`.
    """

    cfg = get_config()
    base = Path(artifacts_dir or cfg.model_artifacts_dir)
    _ensure_artifact_dir(base)

    if not force and is_model_fresh(str(base)):
        logger.info(
            "Model is fresh (under %dh old) — attempting to reuse cached metrics.",
            MODEL_FRESH_HOURS,
        )
        _, _, existing = load_latest_model(str(base))
        if existing is not None and existing.metrics_path.exists():
            try:
                cached = json.loads(existing.metrics_path.read_text())
                metrics_by_horizon: Dict[int, Dict[str, float]] = {
                    int(h): cached[f"t{h}"] for h in TARGET_HORIZONS if f"t{h}" in cached
                }
                if metrics_by_horizon:
                    return metrics_by_horizon, existing
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not read cached metrics (%s); retraining.", exc)

    obs_df = _load_observations_from_db()
    if obs_df.empty or len(obs_df) < MIN_ROWS_TO_TRAIN:
        raise ValueError(
            f"Need at least {MIN_ROWS_TO_TRAIN} observation rows to train; "
            f"got {len(obs_df)}."
        )

    logger.info("Building feature frame from %d observations...", len(obs_df))
    feats = build_feature_frame(obs_df)
    if feats.empty:
        raise ValueError("Feature frame is empty after feature engineering.")

    feats = build_targets(feats, horizons=TARGET_HORIZONS)
    if feats.empty:
        raise ValueError("No rows survived target construction (insufficient history).")

    metrics_by_horizon: Dict[int, Dict[str, float]] = {}
    for h in TARGET_HORIZONS:
        _, metrics = _train_and_evaluate(feats, h)
        metrics_by_horizon[h] = metrics
        logger.info(
            "Horizon t=%dh: MAE=%.3f RMSE=%.3f R²=%.3f",
            h,
            metrics["mae"],
            metrics["rmse"],
            metrics["r2"],
        )

    # Persist artifacts (full-data refit for max signal)
    version = _version_tag()
    t6_path = base / f"model_t6_{version}.joblib"
    t24_path = base / f"model_t24_{version}.joblib"
    metrics_path = base / f"metrics_{version}.json"

    joblib.dump(_refit_full(feats, 6), t6_path)
    joblib.dump(_refit_full(feats, 24), t24_path)

    metrics_payload = {
        "version": version,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "t6": metrics_by_horizon[6],
        "t24": metrics_by_horizon[24],
        "n_observations": int(len(obs_df)),
        "n_features": int(
            len(_feature_target_split(feats, "target_t6")[0].columns)
        ),
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2))

    artifacts = ModelArtifacts(
        model_dir=base,
        model_t6_path=t6_path,
        model_t24_path=t24_path,
        metrics_path=metrics_path,
        model_version=version,
    )
    logger.info("Wrote model artifacts: %s", artifacts.to_dict())
    return metrics_by_horizon, artifacts


__all__ = [
    "GBR_DEFAULTS",
    "TARGET_HORIZONS",
    "TRAIN_FRACTION",
    "MIN_ROWS_TO_TRAIN",
    "MODEL_FRESH_HOURS",
    "ModelArtifacts",
    "is_model_fresh",
    "load_latest_model",
    "train_models",
]
