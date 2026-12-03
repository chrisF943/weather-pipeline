# Weather Pipeline

[![Dashboard](https://img.shields.io/website?url=https%3A%2F%2Fisobarlive.netlify.app&label=dashboard&up_message=live&down_message=down&up_color=brightgreen&down_color=red)](https://isobarlive.netlify.app)
[![Hourly Pipeline](https://github.com/chrisF943/weather-pipeline/actions/workflows/pipeline.yml/badge.svg)](https://github.com/chrisF943/weather-pipeline/actions/workflows/pipeline.yml)

**Live dashboard: [isobarlive.netlify.app](https://isobarlive.netlify.app)**

A small, production-shaped Python pipeline that runs unattended every hour:

1. Pulls current (measured) weather from the **OpenWeatherMap** REST API for five cities
2. Standardizes, cleans, and anomaly-flags the records
3. Upserts them into **Neon Postgres** (local SQLite fallback for dev and tests)
4. Trains two `GradientBoostingRegressor` forecasting models (6h and 24h horizons)
5. Forecasts each city 6h and 24h ahead from its latest measured hour, scored against a "no change" baseline
6. Runs hourly on **GitHub Actions**; a **Netlify** dashboard reads the results live

## Deployment

```
GitHub Actions (cron, hourly)  ──►  run_pipeline.py  ──►  Neon Postgres
                                                              │
                         isobarlive.netlify.app  ◄──  Netlify Function (read-only role)
```

* **Pipeline:** `.github/workflows/pipeline.yml` runs `python run_pipeline.py` at the top of
  every hour (UTC), plus on-demand via *Run workflow*. Secrets: `OPENWEATHER_API_KEY`,
  `DATABASE_URL`. A run fails (red) if ingestion fetches no records.
* **Dashboard:** `dashboard/` is a React + Vite + TypeScript app on Netlify. Its single
  function, `/api/data`, queries Neon as the `dashboard_reader` role, which can only read.
  The database URL lives in Netlify's environment, never in the browser.

```
              OpenWeatherMap current observations (forecast used only at predict time)
                          │
                          ▼
                  ┌──────────────────┐
                  │   ingestion/     │   requests + tenacity retries
                  │ openweather_client│
                  └──────────────────┘
                          │  normalized records
                          ▼
                  ┌──────────────────┐
                  │   processing/    │   Kelvin→C, UTC, dedup,
                  │  standardize     │   ffill+interpolate, anomaly flag
                  └──────────────────┘
                          │  DataFrame
                          ▼
                  ┌──────────────────┐
                  │   storage/       │   SQLAlchemy 2.x
                  │  db / schema /   │   SQLite or PostgreSQL
                  │   upsert         │   ON CONFLICT DO UPDATE
                  └──────────────────┘
                          │  weather_observations
                          ▼
                  ┌──────────────────┐
                  │   modeling/      │   lag/roll/calendar features
                  │ features / train │   GradientBoostingRegressor x2
                  │   / predict      │   (6h, 24h) → joblib
                  └──────────────────┘
                          │  weather_predictions
                          ▼
                  ┌──────────────────┐
                  │   storage/       │   ON CONFLICT DO UPDATE
                  │   upsert         │
                  └──────────────────┘
```

## Project layout

```
weather-pipeline/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── netlify.toml             # Netlify build config (base: dashboard/)
├── .github/workflows/
│   └── pipeline.yml         # hourly GitHub Actions run
├── config.py                # Loads .env, exposes typed AppConfig
├── scheduler.py             # APScheduler hourly loop for running locally
├── run_pipeline.py          # CLI: runs one full cycle and exits
├── ingestion/
│   └── openweather_client.py
├── processing/
│   └── standardize.py
├── storage/
│   ├── db.py                # engine + session helpers (SQLite fallback)
│   ├── schema.py            # ORM models: weather_observations, weather_predictions
│   └── upsert.py            # dialect-aware upsert helpers
├── modeling/
│   ├── features.py          # lag/rolling/calendar features + targets
│   ├── train.py             # GBR training + serialization
│   └── predict.py           # 6h / 24h forecasts from measured data
├── dashboard/               # Netlify dashboard (React + Vite + TS)
│   ├── netlify/functions/data.mts   # /api/data, read-only Neon query
│   └── src/                 # App, charts, data shaping
└── tests/
    ├── conftest.py
    ├── test_standardize.py
    ├── test_features.py
    ├── test_train.py
    ├── test_upsert.py
    ├── test_run_pipeline.py
    └── test_openweather_client.py
```

## Setup

```bash
git clone <this repo>
cd weather-pipeline
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# edit .env to set OPENWEATHER_API_KEY and (optionally) DATABASE_URL
```

### Environment variables

| Variable                | Default                | Purpose                                                                 |
|-------------------------|------------------------|-------------------------------------------------------------------------|
| `OPENWEATHER_API_KEY`   | (empty)                | OpenWeatherMap API key. Required for live ingestion.                    |
| `WEATHER_CITIES`        | `London`               | Comma-separated list of cities to ingest.                               |
| `DATABASE_URL`          | (empty)                | Any SQLAlchemy URL. If empty, storage falls back to local SQLite. See the storage note below. |
| `MODEL_ARTIFACTS_DIR`   | `./artifacts`          | Where joblib models + metrics.json are written.                         |
| `LOG_LEVEL`             | `INFO`                 | `DEBUG` / `INFO` / `WARNING` / `ERROR`.                                 |
| `FORCE_TRAIN`           | `false`                | Retrain even when a fresh model already exists.                         |

### Storage: what actually works

`DATABASE_URL` is passed to SQLAlchemy verbatim — the dialect is whatever the
URL says.

* **SQLite** (empty var) — the default. Single-process; fine for dev and a
  single-node scheduler.
* **PostgreSQL** — works by changing only the connection string. The non-SQLite
  branch of `storage/upsert.py` builds a PostgreSQL `INSERT ... ON CONFLICT`.
  A managed host such as [Neon](https://neon.tech) is the intended next step.
* **Azure SQL / SQL Server** — *not* drop-in, despite the variable name. T-SQL has
  no `ON CONFLICT`; the upsert would need rewriting as a `MERGE`. Don't assume it
  works until that's done.

## How to run

```bash
# One full cycle, skip training:
python run_pipeline.py --skip-train

# One full cycle, retrain models, then predict:
python run_pipeline.py --force-train

# Hourly scheduler on your own machine (production uses GitHub Actions):
python scheduler.py

# Dashboard locally (reads DATABASE_URL from dashboard/.env):
cd dashboard && npm install && npm run dev
```

If `OPENWEATHER_API_KEY` is missing or invalid, the ingestion step fails
**gracefully** and the rest of the cycle continues (using whatever data
is already in the DB). This keeps dev/test/CI runs viable without a key.

## How to add a new city

Just edit `.env` and append the city to `WEATHER_CITIES`:

```
WEATHER_CITIES=London,Tokyo,New York,Berlin
```

The next pipeline run will ingest the new city automatically.

## Testing

```bash
pytest -v
```

Tests are designed to run without any network or real database:

* `test_openweather_client.py` mocks the OpenWeatherMap REST endpoints with `responses`.
* `test_upsert.py` and `test_train.py` use a SQLite in-memory database.
* `test_standardize.py` and `test_features.py` are pure-Python.

There are 32 tests covering standardization, feature engineering, training,
upsert behavior, and the OpenWeather client.

## ML model rationale

We train two **GradientBoostingRegressor** models (scikit-learn), one for
the 6-hour horizon and one for the 24-hour horizon, on lag, rolling, and
calendar features.

* **Captures non-linear interactions** between lag values, rolling stats,
  and calendar features without manual feature engineering.
* **Robust to feature scale** — no need to standardize temperature vs. pressure.
* **Doesn't require stationarity** the way ARIMA / SARIMA does, which is a
  property we don't have for short, weather-driven time series.
* **No deep-learning infrastructure needed** for a few thousand hourly
  observations per city; GBR trains in seconds and serializes to a few MB
  of disk.
* **Out-of-sample honest evaluation**: chronological 80/20 split, no random
  shuffling, MAE/RMSE/R² reported per horizon.

## Data flow & table schemas

### `weather_observations` (raw + standardized)

| Column               | Type             | Notes                                           |
|----------------------|------------------|-------------------------------------------------|
| id                   | INTEGER PK       | autoincrement                                   |
| city                 | VARCHAR(128)     | indexed                                         |
| timestamp            | DATETIME (tz)    | UTC; unique with city                           |
| temperature_c        | FLOAT            |                                                 |
| feels_like_c         | FLOAT NULL       |                                                 |
| humidity_pct         | FLOAT NULL       |                                                 |
| pressure_hpa         | FLOAT NULL       |                                                 |
| wind_speed_mps       | FLOAT NULL       |                                                 |
| wind_direction_deg   | FLOAT NULL       |                                                 |
| weather_condition    | VARCHAR(128)     | human description from `weather[0].description` |
| cloudiness_pct       | FLOAT NULL       |                                                 |
| visibility_m         | FLOAT NULL       |                                                 |
| anomaly_flag         | BOOLEAN          | default `false`                                 |
| anomaly_reason       | VARCHAR(256)     | e.g. `temperature_out_of_range`                 |
| inserted_at          | DATETIME (tz)    | default `now()`                                 |

UNIQUE(`city`, `timestamp`).

### `weather_predictions` (model output)

| Column                    | Type             | Notes                          |
|---------------------------|------------------|--------------------------------|
| id                        | INTEGER PK       |                                |
| city                      | VARCHAR(128)     |                                |
| predicted_for_timestamp   | DATETIME (tz)    | UTC                            |
| predicted_temperature     | FLOAT            | °C                             |
| model_version             | VARCHAR(64)      | e.g. `20240101_120000`         |
| generated_at              | DATETIME (tz)    | when the prediction ran        |

UNIQUE(`city`, `predicted_for_timestamp`).

## Limitations & extensions

* **3-hour forecast cadence**. The free OpenWeatherMap `/forecast` endpoint
  gives 3-hour slots, not hourly. We linearly interpolate to a 1-hour
  grid for the next 24 hours and predict on top of that grid. The
  One Call API 3.0 endpoint (`/data/3.0/onecall`) provides true hourly
  data and would remove the interpolation step.
* **No holiday / sunrise / sunset features** in the calendar set.
  Easy to add as additional columns in `modeling/features.py`.
* **Two horizons only** (6h and 24h). Adding more is a one-line change
  in `TARGET_HORIZONS`.
* **No probabilistic forecasts** — GBR outputs point estimates only.
  For prediction intervals you would need quantile regression or a
  conformal-prediction wrapper.
* **SQLite fallback is single-process**. For multi-process schedulers
  consider a file URL with WAL mode, or move to PostgreSQL.
* **Full history is loaded per run**. `_load_observations_from_db()` reads every
  observation row into one DataFrame for both training and prediction. Fine at
  the current scale; at ~10M+ rows this wants a time-bounded query, or a
  columnar dump (Parquet + DuckDB) for the training scan.
