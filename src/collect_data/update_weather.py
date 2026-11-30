"""Keep hourly historical weather matched to the local energy CSV.

Run independently: python -m src.collect_data.update_weather
The energy collector also calls update_weather_csv() after saving measurements.
"""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import requests

import config
from src.collect_data.get_weather import get_weather_history


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE = "https://archive-api.open-meteo.com/v1/archive"


def energy_hours(energy_csv):
    """Match the interval-ending hours used by prepare_generation()."""
    energy = pd.read_csv(energy_csv, usecols=["timestamp_utc"])
    times = pd.to_datetime(energy["timestamp_utc"], utc=True, errors="raise")
    if times.isna().any():
        raise ValueError("Energy CSV contains missing timestamps.")
    if times.empty:
        return pd.DatetimeIndex([], tz="UTC", name="time")
    # Readings from 12:00 through 12:55 belong to the hour ending at 13:00.
    first_hour = times.min().floor("1h") + pd.Timedelta(hours=1)
    last_hour = times.max().floor("1h") + pd.Timedelta(hours=1)
    return pd.date_range(first_hour, last_hour, freq="1h", name="time")


def clean_weather(weather):
    """Validate timestamps and keep missing values missing."""
    if not isinstance(weather.index, pd.DatetimeIndex) or weather.index.tz is None:
        raise ValueError("Weather needs timezone-aware timestamps.")
    if weather.index.hasnans or not weather.index.is_unique:
        raise ValueError("Weather timestamps must be present and unique.")
    if not (weather.index == weather.index.floor("1h")).all():
        raise ValueError("Weather timestamps must be hourly.")
    if not set(config.WEATHER_VARIABLES).issubset(weather.columns):
        raise ValueError("Weather response is missing requested columns.")
    weather = weather[config.WEATHER_VARIABLES].copy()
    weather.index = weather.index.tz_convert("UTC")
    weather.index.name = "time"
    weather = weather.apply(pd.to_numeric, errors="coerce")
    return weather.where(np.isfinite(weather)).sort_index()


def save_weather(weather, path, energy_csv):
    """Save each completed month so later failures keep previous progress."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    weather.to_csv(temporary, index_label="time")
    temporary.replace(path)
    metadata = {
        "source": SOURCE,
        "latitude": config.LATITUDE,
        "longitude": config.LONGITUDE,
        "altitude_m": config.ALTITUDE_M,
        "timezone": "UTC",
        "energy_csv": str(energy_csv.resolve()),
        "rows": len(weather),
        "first_hour_utc": None if weather.empty else weather.index.min().isoformat(),
        "last_hour_utc": None if weather.empty else weather.index.max().isoformat(),
        "missing_weather_hours": int(weather.isna().any(axis=1).sum()),
        "variables": config.WEATHER_VARIABLES,
        "units": {"radiation": "W/m2", "temperature_2m": "C",
                  "wind_speed_10m": "m/s", "cloud_cover": "%",
                  "snowfall": "cm", "snow_depth": "m"},
        "checked_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "note": "Historical model/reanalysis weather, not station measurements or "
                "verified day-ahead forecasts. Radiation is a preceding-hour mean. "
                "Unavailable values stay blank and are retried on the next update.",
    }
    sidecar = path.with_suffix(".metadata.json")
    temporary = sidecar.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    temporary.replace(sidecar)


def update_weather_csv(energy_csv=None, weather_csv=None):
    """Create the cache or fetch missing hours, including gaps and backfills.

    Use the configured shelter coordinates, not the plant's timezone as a
    location. A custom energy CSV gets a weather.csv in the same directory.
    """
    energy_csv = Path(energy_csv) if energy_csv is not None else PROJECT_ROOT / config.RAW_DATA_PATH
    path = Path(weather_csv) if weather_csv is not None else energy_csv.with_name("weather.csv")
    if path.resolve() == energy_csv.resolve():
        raise ValueError("Energy and weather must use different CSV paths.")
    hours = energy_hours(energy_csv)
    weather = pd.DataFrame(
        index=pd.DatetimeIndex([], tz="UTC", name="time"),
        columns=config.WEATHER_VARIABLES, dtype=float,
    )
    if path.exists():
        saved = pd.read_csv(path)
        if "time" not in saved:
            raise ValueError("Weather CSV needs a time column.")
        # Refuse ambiguous local timestamps instead of guessing their timezone.
        if any(pd.isna(pd.Timestamp(value)) or pd.Timestamp(value).tzinfo is None
               for value in saved["time"]):
            raise ValueError("Saved weather timestamps need explicit UTC offsets.")
        saved["time"] = pd.to_datetime(saved["time"], utc=True, errors="raise")
        weather = clean_weather(saved.set_index("time"))
        sidecar = path.with_suffix(".metadata.json")
        if not weather.empty and not sidecar.exists():
            raise ValueError("Weather metadata is missing; cannot verify its location.")
        if sidecar.exists():
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            for key, value in [("latitude", config.LATITUDE), ("longitude", config.LONGITUDE),
                               ("altitude_m", config.ALTITUDE_M)]:
                if metadata.get(key) != value:
                    raise ValueError("Weather cache location differs from config.py.")
    # Keep existing hours when an explicitly shorter energy export is supplied.
    target = weather.index.union(hours).sort_values()
    weather = weather.reindex(target)
    missing = weather.reindex(hours).isna().any(axis=1)
    # Recent reanalysis can be delayed/revised. Recheck the latest seven UTC days.
    recent = hours >= pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=7)
    selected = hours[missing.to_numpy() | recent]
    days = pd.DatetimeIndex(selected.normalize().unique()).sort_values()
    months = sorted(set(days.strftime("%Y-%m")))
    for month in months:
        month_days = days[days.strftime("%Y-%m") == month]
        print(f"Updating weather for {month}: {len(month_days)} UTC days.", flush=True)
        fresh = get_weather_history(days=month_days.strftime("%Y-%m-%d").tolist(),
                                    variables=config.WEATHER_VARIABLES)
        fresh = clean_weather(fresh)
        fresh = fresh.loc[fresh.index.isin(hours)]
        if fresh.empty or fresh.isna().all().all():
            raise ValueError("No usable weather returned; existing cache was preserved.")
        # New non-missing data wins; a blank must not erase an existing value.
        weather = fresh.combine_first(weather).reindex(target).sort_index()
        save_weather(weather, path, energy_csv)
    # Also creates headers for an empty energy CSV, without requesting weather.
    save_weather(weather, path, energy_csv)
    missing_count = int(weather.reindex(hours).isna().any(axis=1).sum())
    print(f"Saved {path}: {len(weather):,} hours; "
          f"{missing_count:,} energy hours with missing weather.", flush=True)
    return weather


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--energy-csv", type=Path, default=PROJECT_ROOT / config.RAW_DATA_PATH)
    parser.add_argument("--weather-csv", type=Path)
    arguments = parser.parse_args()
    try:
        update_weather_csv(arguments.energy_csv, arguments.weather_csv)
    except (ValueError, KeyError, OSError, requests.RequestException) as error:
        parser.exit(1, f"Weather update stopped: {error}\n")
