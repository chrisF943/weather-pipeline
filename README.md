# Weather Pipeline

A small, production-shaped Python pipeline that:

1. Pulls current (measured) weather from the **OpenWeatherMap** REST API for one or more cities
2. Standardizes, cleans, and anomaly-flags the records
3. Persists them via SQLAlchemy — **SQLite** today, **PostgreSQL** when it outgrows that
4. Trains two `GradientBoostingRegressor` forecasting models (6h and 24h horizons)
5. Regenerates next-24h predictions every run and upserts them back to the DB
6. Runs either on a schedule (APScheduler) or as a one-shot CLI / Azure Function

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
├── config.py                # Loads .env, exposes typed AppConfig
├── scheduler.py             # APScheduler hourly loop (or Azure Function snippet)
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
│   └── predict.py           # next-24h prediction
└── tests/
    ├── conftest.py
    ├── test_standardize.py
    ├── test_features.py
    ├── test_train.py
    ├── test_upsert.py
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
# edit .env to set OPENWEATHER_API_KEY and (optionally) AZURE_SQL_CONN_STR
```

### Environment variables

| Variable                | Default                | Purpose                                                                 |
|-------------------------|------------------------|-------------------------------------------------------------------------|
| `OPENWEATHER_API_KEY`   | (empty)                | OpenWeatherMap API key. Required for live ingestion.                    |
| `WEATHER_CITIES`        | `London`               | Comma-separated list of cities to ingest.                               |
| `AZURE_SQL_CONN_STR`    | (empty)                | Any SQLAlchemy URL. If empty, storage falls back to local SQLite. See the storage note below. |
| `MODEL_ARTIFACTS_DIR`   | `./artifacts`          | Where joblib models + metrics.json are written.                         |
| `LOG_LEVEL`             | `INFO`                 | `DEBUG` / `INFO` / `WARNING` / `ERROR`.                                 |
| `FORCE_TRAIN`           | `false`                | Retrain even when a fresh model already exists.                         |

### Storage: what actually works

The env var is named `AZURE_SQL_CONN_STR` for historical reasons, but it is passed
to SQLAlchemy verbatim — the dialect is whatever the URL says.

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
# One full cycle, default cities (London), skip training:
python run_pipeline.py --skip-train

# One full cycle, retrain models, then predict:
python run_pipeline.py --force-train

# Hourly scheduler (BlockingScheduler — single node):
python scheduler.py
```

If `OPENWEATHER_API_KEY` is missing or invalid, the ingestion step fails
**gracefully** and the rest of the cycle continues (using whatever data
is already in the DB). This keeps dev/test/CI runs viable without a key.

### Azure Function timer trigger

`scheduler.py` includes a 15-line `function_app.py` skeleton showing how
the same `run_pipeline()` function is callable as an Azure Function
timer trigger — paste it into a Function project and you're done.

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

There are 25 tests covering standardization, feature engineering, training,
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
