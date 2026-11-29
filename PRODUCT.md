# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

React + Vite + TypeScript single-page app in `dashboard/`, deployed on Netlify (auto-publish from the GitHub repo, `netlify.toml` with base `dashboard`). Data comes from one Netlify Function that queries Neon Postgres through a read-only role. Chosen by the owner over Streamlit because the dashboard is a shared public link that must be always on.

## Users

People the owner shares the link with while presenting the project as a portfolio piece. Both audiences matter: recruiters and hiring managers who skim in seconds and need to see it is live and real, and technical reviewers (engineers, data people) who dig into pipeline health and model accuracy. Serve the quick read first, technical depth below it.

## Product Purpose

Prove that the weather pipeline is a real, continuously running data/ML system. The dashboard is the public face of the project: it shows live data arriving every hour, the pipeline's own health, and how well the forecasting model performs. Success is a visitor leaving convinced the engineering works, not just that the weather looks nice.

## Positioning

Not a weather app. The weather is the demo data; the subject is the pipeline: hourly ingestion of measured observations from OpenWeatherMap for five cities, storage in Postgres, and gradient-boosted models forecasting temperature 6h and 24h ahead, all running unattended on GitHub Actions.

## Operating Context

- Pipeline runs hourly (UTC) on GitHub Actions; one measured reading per city per run (Tokyo, London, New York, Sydney, Cairo).
- Tables: `weather_observations` (temperature, feels-like, humidity, pressure, wind speed/direction, condition, cloudiness, visibility, anomaly flag) and `weather_predictions` (city, predicted-for time, predicted temperature, model version, generated-at).
- The model needs about 3 days of hourly history before it trains, so predictions and accuracy are empty at launch and fill in over time.
- Visitors arrive from a link, usually once, on desktop or mobile.

## Capabilities and Constraints

- Read-only: the dashboard never writes. Database credentials live only in the Netlify Function's environment, never in the browser.
- Agreed views: latest reading per city with data freshness; temperature history with a time-range picker; forecast vs actual; humidity, pressure, and wind small multiples; current-temperature city comparison; model accuracy (error over time, latest training metrics); pipeline-health timeline flagging missed hours.
- Empty states are first-class: forecast and accuracy views must explain why they are empty and when they will fill, rather than looking broken.
- Training metrics (MAE/RMSE/R²) are currently written to `artifacts/metrics_*.json` on ephemeral runners and are not stored in the database; surfacing them needs a decision (persist to DB) before that view can show them.

## Evidence on Hand

- Live data in Neon since 2026-11-29 (UTC), growing hourly.
- Public GitHub repo: https://github.com/chrisF943/weather-pipeline
- No model predictions yet; no fabricated forecasts, accuracy numbers, or uptime claims may appear before real data supports them.

## Product Principles

1. Engineering is the story: freshness, run health, and model accuracy are first-class, not footnotes.
2. Honest by construction: every number shown comes from the database; gaps and empty states are shown plainly.
3. Seconds to understand, depth on demand: a recruiter gets it from the first screen, a reviewer finds the detail below.
4. Live, not a screenshot: the page makes clear the data is current and when it last updated.
