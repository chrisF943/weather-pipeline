"""Hourly scheduler for the weather pipeline.

Runs the full pipeline (ingest → process → upsert → train → predict → upsert)
on an interval/cron trigger. Exceptions are caught and logged so the
scheduler never crashes.

The same `run_pipeline()` function is reusable as an Azure Function timer
trigger. Example `function_app.py` skeleton:

    import azure.functions as func
    from run_pipeline import run_pipeline

    app = func.FunctionApp()

    @app.timer_trigger(schedule="0 0 * * * *", arg_name="timer",
                       run_on_startup=False, use_monitor=True)
    def weather_pipeline_timer(timer: func.TimerRequest) -> None:
        if timer.past_due:
            # don't pile up runs if we fell behind
            return
        run_pipeline()

Run with:
    python scheduler.py
"""

from __future__ import annotations

import logging
from typing import Optional

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.interval import IntervalTrigger

from run_pipeline import run_pipeline

logger = logging.getLogger(__name__)


def _safe_run() -> None:
    """Wrap `run_pipeline` so the scheduler never dies on an exception."""

    try:
        run_pipeline()
    except Exception as exc:  # noqa: BLE001
        logger.exception("Pipeline iteration failed: %s", exc)


def start_scheduler(
    interval_minutes: int = 60,
    run_on_start: bool = True,
) -> BlockingScheduler:
    """Build and start a `BlockingScheduler` that runs the pipeline hourly.

    Args:
        interval_minutes: How often to fire (in minutes). Default 60.
        run_on_start: When True, fire the pipeline immediately on startup.
    """

    scheduler = BlockingScheduler()
    scheduler.add_job(
        _safe_run,
        trigger=IntervalTrigger(minutes=interval_minutes),
        id="weather_pipeline",
        name="weather_pipeline",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )
    logger.info("Scheduler armed: every %d minutes.", interval_minutes)
    if run_on_start:
        logger.info("Running an initial pipeline pass on startup.")
        _safe_run()
    scheduler.start()
    return scheduler


def main() -> None:
    """CLI entry point for the scheduler."""

    logging.getLogger().setLevel(logging.INFO)
    start_scheduler()


if __name__ == "__main__":  # pragma: no cover
    main()
