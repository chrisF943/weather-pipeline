"""Exit-code contract of `run_pipeline` (what the GitHub Actions run reports)."""

from __future__ import annotations

import run_pipeline as rp


def _stub_io(monkeypatch, records):
    monkeypatch.setattr(rp, "init_db", lambda: None)
    monkeypatch.setattr(rp, "upsert_observations", lambda df: len(df))
    monkeypatch.setattr(
        rp.OpenWeatherClient, "fetch_observations", lambda self: records
    )


def test_exit_code_nonzero_when_ingest_fetches_nothing(monkeypatch):
    _stub_io(monkeypatch, [])
    assert rp.run_pipeline(skip_train=True, skip_predict=True) == 1


def test_exit_code_zero_when_ingest_succeeds(monkeypatch):
    _stub_io(
        monkeypatch,
        [{"timestamp": "2024-06-01T00:00:00Z", "city": "X", "temperature_c": 10.0}],
    )
    assert rp.run_pipeline(skip_train=True, skip_predict=True) == 0


def test_skip_ingest_is_not_a_failure(monkeypatch):
    _stub_io(monkeypatch, [])
    assert rp.run_pipeline(skip_ingest=True, skip_train=True, skip_predict=True) == 0
