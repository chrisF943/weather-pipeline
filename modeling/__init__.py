"""Machine learning modeling for the weather pipeline.

Builds lag/rolling feature sets, trains two GradientBoostingRegressor models
(6h and 24h horizons), and regenerates the next-24h predictions for each city.
"""

from modeling.features import build_feature_frame, build_targets
from modeling.predict import predict_next_24h
from modeling.train import (
    GBR_DEFAULTS,
    ModelArtifacts,
    is_model_fresh,
    load_latest_model,
    train_models,
)

__all__ = [
    "build_feature_frame",
    "build_targets",
    "predict_next_24h",
    "train_models",
    "load_latest_model",
    "is_model_fresh",
    "ModelArtifacts",
    "GBR_DEFAULTS",
]
