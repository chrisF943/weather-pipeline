# Weather Pipeline

Python pipeline: pull weather from OpenWeatherMap for N cities, standardize it,
persist it, train two forecasting models, write next-24h predictions back.
Small but production-shaped. See `README.md` for the long-form walkthrough.

## Data flow

```
OpenWeather current observation (measured only — see below)
  → ingestion/openweather_client   requests + tenacity retries, normalize
  → processing/standardize         Kelvin→C, UTC, dedup, interpolate, anomaly-flag
  → storage/{db,schema,upsert}     SQLAlchemy 2.x, dialect-aware ON CONFLICT upsert
  → modeling/features              lag / rolling / calendar features
  → modeling/train                 2× GradientBoostingRegressor (6h, 24h) → joblib
  → modeling/predict               next-24h temp → upsert weather_predictions
```

Entry points: `run_pipeline.py` (one-shot CLI) and `scheduler.py` (APScheduler
hourly loop for local use). Both call the same `run_pipeline()`.

**Production runs on GitHub Actions** (`.github/workflows/pipeline.yml`), against
Neon. GitHub's own `schedule` dropped most hourly runs, so the hourly trigger is a
Netlify scheduled function (`dashboard/netlify/functions/trigger-pipeline.mts`,
`@hourly`) calling `workflow_dispatch`, using Netlify secret `GITHUB_TOKEN`
(fine-grained, this repo only, Actions read/write). The workflow's own cron
(`17 * * * *`) is a backup; a double run in one hour is harmless (idempotent upsert). Repo secrets:
`OPENWEATHER_API_KEY`, `DATABASE_URL`. `run_pipeline()` exits 1 when ingestion
fetched nothing, so a bad key or API outage shows as a failed run. Runners are
ephemeral, so `artifacts/` doesn't persist and every run retrains (seconds).

## Commands

```bash
source .venv/bin/activate
python run_pipeline.py --skip-train      # ingest → store, no training
python run_pipeline.py --force-train     # full cycle, retrain
python scheduler.py                      # self-hosted hourly loop
pytest -q                                # 28 tests, no network/DB needed
```

## State & constraints

- **Storage: Neon Postgres** (project `Weather Pipeline`, id `quiet-water-07069432`,
  pg 18, pooled endpoint). `DATABASE_URL` empty → local SQLite fallback (`weather.db`). The non-SQLite
  branch in `storage/upsert.py` emits a **PostgreSQL** `ON CONFLICT` — so Postgres
  works by only changing the connection string. SQL Server does **not**: it has no
  `ON CONFLICT` and would need a `MERGE` rewrite. Don't assume Azure SQL is drop-in.
- **Secrets are env-only** — `.env` (gitignored), never committed. Keys:
  `OPENWEATHER_API_KEY`, `WEATHER_CITIES` (currently Tokyo, London, New York,
  Sydney, Cairo).
- **Ingestion fails gracefully** — missing/invalid API key logs an error and the
  cycle continues on whatever is already in the DB. Keeps dev/CI runnable.
- **Deps are pinned (`==`)** in `requirements.txt` to the versions the tests pass
  on. Bump deliberately and rerun `pytest`. Postgres driver is `psycopg` (v3), so
  URLs use the `postgresql+psycopg://` scheme.
- **Only measured observations are stored.** Ingestion calls `/weather` only;
  the 3-hour `/forecast` is fetched live inside `predict.py` as model *input*,
  never persisted. Storing forecasts made the model learn to copy OpenWeather's
  forecast. Consequence: one row per city per run, so training needs roughly
  3 days of hourly `scheduler.py` runs (24h lags + 24h targets) before it fits.
- **Features snap to the hour and bridge gaps ≤ `MAX_INTERP_GAP_HOURS` (3).**
  Without this, off-hour timestamps vanished in the hourly reindex and
  `*_lag_1` was NaN on every row.
- **Model split is chronological** (last 20% = validation), never shuffled — no
  temporal leakage. Metrics come from the val model; the serialized artifact is
  refit on all data.
- **Tests never touch network or a real DB** — `responses` mocks HTTP,
  in-memory SQLite for storage. Keep it that way.

## Conventions

- Comments carry non-obvious rationale only; no docstrings that restate the name.
- New city → append to `WEATHER_CITIES` in `.env`, nothing else.
- New horizon → one entry in `TARGET_HORIZONS` (`modeling/train.py`).