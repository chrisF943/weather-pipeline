"""CLI entry point: run a single full pipeline cycle and exit.

This is the same code path used by the scheduler and the Azure Function
timer trigger. Use `--skip-train` to retrain less often (e.g. in tests
or when the network cannot reach Azure SQL).

Usage:
    python run_pipeline.py
    python run_pipeline.py --skip-train
    python run_pipeline.py --force-train
    python run_pipeline.py --skip-predict
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Optional

from config import get_config
from ingestion.openweather_client import OpenWeatherClient
from modeling.predict import predict_next_24h
from modeling.train import is_model_fresh, train_models
from processing.standardize import clean_records
from storage.db import init_db
from storage.upsert import upsert_observations

logger = logging.getLogger(__name__)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one weather pipeline cycle.")
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip model training (use existing model if fresh enough).",
    )
    parser.add_argument(
        "--force-train",
        action="store_true",
        help="Force model retraining even if a fresh model exists.",
    )
    parser.add_argument(
        "--skip-predict",
        action="store_true",
        help="Skip the prediction step (useful for fast iteration).",
    )
    parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="Skip OpenWeather ingestion (use existing DB rows).",
    )
    return parser.parse_args(argv)


def run_pipeline(
    skip_train: bool = False,
    force_train: bool = False,
    skip_predict: bool = False,
    skip_ingest: bool = False,
) -> int:
    """Execute one full cycle.

    Returns 1 when ingestion was attempted but fetched nothing (bad key, API
    down), so a scheduler marks the run failed instead of silently green.
    Training/prediction still run on existing data either way.
    """

    cfg = get_config()
    logger.info("=" * 60)
    logger.info("Weather pipeline run starting (cities=%s)", cfg.weather_cities)

    init_db()
    records = []
    if not skip_ingest:
        client = OpenWeatherClient(api_key=cfg.openweather_api_key)
        try:
            records = client.fetch_observations()
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "OpenWeather ingestion failed (%s); continuing with whatever "
                "data is already in the DB.",
                exc,
            )
    else:
        logger.info("Skipping ingestion (per CLI flag).")

    if records:
        df = clean_records(records)
        if not df.empty:
            n = upsert_observations(df)
            logger.info("Persisted %d observation row(s).", n)
        else:
            logger.info("Standardization produced an empty frame; nothing to upsert.")
    else:
        logger.info("No new records to process.")

    if skip_train:
        logger.info("Skipping model training (per CLI flag).")
    else:
        try:
            if force_train or not is_model_fresh(cfg.model_artifacts_dir):
                metrics, _ = train_models(force=True)
                logger.info("Training metrics: %s", metrics)
            else:
                logger.info("Existing model is fresh; not retraining.")
        except Exception as exc:  # noqa: BLE001
            logger.error("Training failed: %s", exc)

    if skip_predict:
        logger.info("Skipping prediction (per CLI flag).")
    else:
        try:
            preds = predict_next_24h()
            logger.info("Generated %d prediction row(s).", len(preds))
        except Exception as exc:  # noqa: BLE001
            logger.error("Prediction failed: %s", exc)

    if not skip_ingest and not records:
        logger.error("Pipeline run finished, but ingestion fetched no records.")
        return 1
    logger.info("Pipeline run finished.")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    try:
        return run_pipeline(
            skip_train=args.skip_train,
            force_train=args.force_train,
            skip_predict=args.skip_predict,
            skip_ingest=args.skip_ingest,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Pipeline run failed: %s", exc)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
