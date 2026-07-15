"""Standardization and cleaning of raw weather records.

The processing pipeline:
  1. Defensively converts any Kelvin-looking temperature to Celsius.
  2. Forces every timestamp into UTC.
  3. Forward-fills then linearly interpolates missing numeric values per city.
  4. Deduplicates on `(city, timestamp)`, keeping the latest record.
  5. Flags (does NOT drop) anomalies on temperature, humidity, and pressure.

The public entry point is `clean_records(records)`, which returns a
`pandas.DataFrame` ready for the storage layer.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


# Columns we expect on every input record.
CANONICAL_COLUMNS: List[str] = [
    "timestamp",
    "city",
    "temperature_c",
    "feels_like_c",
    "humidity_pct",
    "pressure_hpa",
    "wind_speed_mps",
    "wind_direction_deg",
    "weather_condition",
    "cloudiness_pct",
    "visibility_m",
]

# Anomaly thresholds (inclusive low / exclusive high)
TEMP_MIN_C = -60.0
TEMP_MAX_C = 60.0
HUMIDITY_MIN_PCT = 0.0
HUMIDITY_MAX_PCT = 100.0
PRESSURE_MIN_HPA = 800.0
PRESSURE_MAX_HPA = 1100.0

# Numeric columns that get forward-filled + interpolated
NUMERIC_COLUMNS: List[str] = [
    "temperature_c",
    "feels_like_c",
    "humidity_pct",
    "pressure_hpa",
    "wind_speed_mps",
    "wind_direction_deg",
    "cloudiness_pct",
    "visibility_m",
]


def standardize_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Defensively normalize a single raw record.

    - Parses the timestamp into a timezone-aware UTC `datetime`.
    - Converts Kelvin-looking temperatures to Celsius.
    - Leaves all other fields unchanged.
    """

    out = dict(record)
    # Timestamp -> datetime[UTC]
    ts = out.get("timestamp")
    if isinstance(ts, datetime):
        out["timestamp"] = _ensure_utc(ts)
    elif isinstance(ts, str):
        try:
            parsed = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        except ValueError:
            logger.warning("Bad timestamp %r; leaving as-is.", ts)
        else:
            out["timestamp"] = _ensure_utc(parsed)
    elif isinstance(ts, (int, float)):
        out["timestamp"] = datetime.fromtimestamp(int(ts), tz=timezone.utc)

    # Defensive Kelvin conversion
    for key in ("temperature_c", "feels_like_c"):
        val = out.get(key)
        if isinstance(val, (int, float)) and val > 200:
            out[key] = val - 273.15

    return out


def _ensure_utc(value: datetime) -> datetime:
    """Return `value` as a timezone-aware UTC `datetime`."""

    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _flag_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """Add `anomaly_flag` (bool) and `anomaly_reason` (str) columns to `df`.

    Rows that fail one or more physical-range checks are flagged but kept.
    """

    flags = pd.Series(False, index=df.index)
    reasons: List[Optional[str]] = [None] * len(df)

    def _mark(mask: pd.Series, reason: str) -> None:
        nonlocal flags, reasons
        new_idx = mask & ~flags
        flags = flags | mask
        for i in df.index[new_idx]:
            reasons[df.index.get_loc(i)] = reason
        # Append any additional reasons for already-flagged rows
        for i in df.index[mask & flags]:
            prev = reasons[df.index.get_loc(i)]
            if prev and reason not in prev:
                reasons[df.index.get_loc(i)] = f"{prev}; {reason}"

    temp = df["temperature_c"]
    hum = df["humidity_pct"]
    pres = df["pressure_hpa"]

    _mark((temp < TEMP_MIN_C) | (temp > TEMP_MAX_C), "temperature_out_of_range")
    _mark((hum < HUMIDITY_MIN_PCT) | (hum > HUMIDITY_MAX_PCT), "humidity_out_of_range")
    _mark((pres < PRESSURE_MIN_HPA) | (pres > PRESSURE_MAX_HPA), "pressure_out_of_range")

    df = df.copy()
    df["anomaly_flag"] = flags
    df["anomaly_reason"] = reasons

    n_flagged = int(flags.sum())
    if n_flagged:
        logger.warning("Flagged %d anomalous record(s) (kept, not dropped).", n_flagged)
    return df


def _interpolate_per_city(df: pd.DataFrame) -> pd.DataFrame:
    """Forward-fill then linearly interpolate missing numeric values per city.

    The DataFrame is sorted by `(city, timestamp)` first.
    """

    if df.empty:
        return df

    df = df.sort_values(["city", "timestamp"]).reset_index(drop=True)
    pieces: List[pd.DataFrame] = []
    for _, group in df.groupby("city", sort=False):
        g = group.copy()
        # Interpolate internal gaps linearly, then ffill/bfill any remaining
        # edge NaNs. This implements the spec's "forward-fill then linear
        # interpolation" intent: the linear interpolation handles gaps
        # between known values, and ffill/bfill handles edge cases.
        g[NUMERIC_COLUMNS] = (
            g[NUMERIC_COLUMNS]
            .interpolate(method="linear", limit_direction="both")
            .ffill()
            .bfill()
        )
        pieces.append(g)
    return pd.concat(pieces, ignore_index=True)


def clean_records(records: Iterable[Dict[str, Any]]) -> pd.DataFrame:
    """Clean and standardize a list of raw records into a `pd.DataFrame`.

    Steps applied (in order):
      1. `standardize_record` for defensive unit/timestamp coercion.
      2. Build a DataFrame with the canonical columns (missing -> NaN).
      3. Sort by `(city, timestamp)`, dedup keeping the last value per key.
      4. Forward-fill + linear interpolation of numeric columns per city.
      5. Anomaly flagging (kept, not dropped).

    Returns:
        A DataFrame with the standardized columns plus `anomaly_flag` and
        `anomaly_reason`. Always returns a DataFrame, even when `records`
        is empty.
    """

    raw = [standardize_record(r) for r in records]
    if not raw:
        df = pd.DataFrame(columns=CANONICAL_COLUMNS + ["anomaly_flag", "anomaly_reason"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df["anomaly_flag"] = pd.Series(dtype=bool)
        df["anomaly_reason"] = pd.Series(dtype=object)
        return df

    df = pd.DataFrame(raw)

    # Ensure all canonical columns are present
    for col in CANONICAL_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp", "city"])

    # Cast numerics
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Deduplicate on (city, timestamp) keeping the latest input
    df = df.sort_values("timestamp").drop_duplicates(
        subset=["city", "timestamp"], keep="last"
    )

    # Interpolate missing numerics per city
    df = _interpolate_per_city(df)

    # Anomaly flagging
    df = _flag_anomalies(df)

    # Final column ordering
    df = df[CANONICAL_COLUMNS + ["anomaly_flag", "anomaly_reason"]]
    return df.reset_index(drop=True)


__all__ = [
    "CANONICAL_COLUMNS",
    "clean_records",
    "standardize_record",
    "TEMP_MIN_C",
    "TEMP_MAX_C",
]
