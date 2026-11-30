"""Prepare generation, weather and chronological datasets for learned predictors."""

import numpy as np
import pandas as pd


def normalize_weather_columns(weather):
    """Accept legacy weather names; prefer the shared name when both exist."""
    if not weather.columns.is_unique:
        raise ValueError("Weather column names must be unique.")
    data = weather.copy()
    aliases = {
        "ghi": "shortwave_radiation", "dni": "direct_normal_irradiance",
        "dhi": "diffuse_radiation", "temp_air": "temperature_2m",
        "wind_speed": "wind_speed_10m",
    }
    for alias, name in aliases.items():
        if alias in data:
            if name in data:
                data = data.drop(columns=alias)
            else:
                data = data.rename(columns={alias: name})
    return data


def prepare_generation(plant_data, power_unit, sample_minutes=5, minimum_coverage=10 / 12):
    """Average available readings when hourly coverage meets the chosen minimum.

    Each output timestamp marks the END of an hour, matching Open-Meteo's
    preceding-hour radiation. By default, at least 10 of 12 five-minute readings
    must be valid. Missing samples are not filled; lower-coverage hours are
    excluded. The available-sample mean estimates average power, not a metered
    energy total. Unknown units can remain native.
    """
    required_columns = ["station_id", "timestamp_utc", "generationPower"]
    if not set(required_columns).issubset(plant_data.columns):
        raise ValueError(f"Plant data needs these columns: {required_columns}")
    if power_unit not in ["W", "kW", "native"]:
        raise ValueError("Choose W, kW or native; physical units are not inferred.")
    minutes_per_hour = 60
    if (not isinstance(sample_minutes, int) or isinstance(sample_minutes, bool)
            or sample_minutes <= 0 or minutes_per_hour % sample_minutes != 0):
        raise ValueError("sample_minutes must be a positive divisor of 60.")
    if not 0 < minimum_coverage <= 1:
        raise ValueError("minimum_coverage must be greater than 0 and at most 1.")
    # Keep only the columns we use. Copy them so cleaning won't change the input.
    data = plant_data[required_columns].copy()
    if data.empty or data["station_id"].isna().any():
        raise ValueError("Plant data must contain readings for one station.")
    if data["station_id"].nunique() != 1:
        raise ValueError("Select one station before training a model.")
    data["timestamp_utc"] = pd.to_datetime(data["timestamp_utc"], utc=True, errors="raise")
    if data["timestamp_utc"].isna().any():
        raise ValueError("Plant data contains missing UTC timestamps.")
    if data["timestamp_utc"].duplicated().any():
        raise ValueError("Resolve duplicate timestamps before hourly aggregation.")
    # With 5-minute readings, we expect times like 12:00, 12:05 and 12:10.
    times = data["timestamp_utc"]
    if not (times == times.dt.floor(f"{sample_minutes}min")).all():
        raise ValueError("Readings are not aligned to the configured sampling grid.")
    # A bad or blank reading becomes NaN. A measured zero is still useful.
    data["generationPower"] = pd.to_numeric(data["generationPower"], errors="coerce")
    data["generationPower"] = data["generationPower"].where(
        np.isfinite(data["generationPower"]) & (data["generationPower"] >= 0)
    )
    watts_per_kw = 1000
    unit_divisor = watts_per_kw if power_unit == "W" else 1
    data["generation_power"] = data["generationPower"] / unit_divisor
    data = data.sort_values("timestamp_utc").set_index("timestamp_utc")
    # Readings from 12:00 up to 12:55 go in the row labelled 13:00.
    # This matches the weather data, where radiation is for the previous hour.
    grouped = data["generation_power"].resample("1h", closed="left", label="right")
    hourly = grouped.agg(["mean", "count"]).rename(
        columns={"mean": "generation_power", "count": "valid_samples"}
    )
    # Keep the sample count so we can see why an hourly average is missing.
    expected_samples = minutes_per_hour // sample_minutes
    minimum_valid_samples = int(np.ceil(expected_samples * minimum_coverage))
    hourly["coverage_fraction"] = hourly["valid_samples"] / expected_samples
    hourly["accepted"] = hourly["valid_samples"] >= minimum_valid_samples
    hourly["generation_power"] = hourly["generation_power"].where(
        hourly["accepted"]
    )
    hourly.index.name = "time"
    accepted_samples = int(hourly.loc[hourly["accepted"], "valid_samples"].sum())
    report = {
        "station_id": str(plant_data["station_id"].iloc[0]),
        "raw_rows": len(data),
        "invalid_or_missing_power_rows": int(data["generationPower"].isna().sum()),
        "source_power_unit": power_unit,
        "output_power_unit": "native" if power_unit == "native" else "kW",
        "sample_minutes": sample_minutes,
        "expected_samples_per_hour": expected_samples,
        "minimum_valid_samples_per_hour": minimum_valid_samples,
        "minimum_coverage_fraction": minimum_coverage,
        "hours_in_range": len(hourly),
        "complete_hours": int((hourly["valid_samples"] == expected_samples).sum()),
        "accepted_hours": int(hourly["accepted"].sum()),
        "partial_hours_accepted": int((hourly["accepted"] & (hourly["valid_samples"] < expected_samples)).sum()),
        "excluded_hours": int(hourly["generation_power"].isna().sum()),
        "excluded_hours_percent": float(100 * (~hourly["accepted"]).mean()),
        "valid_samples_in_accepted_hours": accepted_samples,
        "raw_rows_not_used_in_accepted_hours": len(data) - accepted_samples,
        "raw_rows_not_used_percent": float(100 * (len(data) - accepted_samples) / len(data)),
        "target": "mean_available_sampled_generation_power_for_accepted_hours",
    }
    return hourly, report


def prepare_weather(weather):
    """Pick the weather columns we can also get for a future day."""
    # All learned predictors use the same three weather inputs.
    columns = ["shortwave_radiation", "temperature_2m", "wind_speed_10m"]
    if not set(columns).issubset(weather.columns):
        raise ValueError(f"Weather needs these columns: {columns}")
    if not isinstance(weather.index, pd.DatetimeIndex) or weather.index.tz is None:
        raise ValueError("Weather needs timezone-aware timestamps on its index.")
    if weather.index.hasnans or not weather.index.is_unique or weather.empty:
        raise ValueError("Weather timestamps must be non-empty, present and unique.")
    data = weather[columns].copy().sort_index()
    data.index = data.index.tz_convert("UTC")
    # Check the UTC grid: rounding local times can make the repeated autumn
    # DST hour ambiguous even though its UTC offset is already known.
    if not (data.index == data.index.floor("1h")).all():
        raise ValueError("Use hourly weather with interval-ending timestamps.")
    for column in columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")
        data[column] = data[column].where(np.isfinite(data[column]))
    # Negative radiation/wind are invalid; a missing value is never made zero.
    for column in ["shortwave_radiation", "wind_speed_10m"]:
        data[column] = data[column].where(data[column] >= 0)
    return data


def build_training_data(hourly_generation, weather):
    """Match observations to weather by the exact UTC interval-ending hour."""
    weather_data = prepare_weather(weather)
    if "generation_power" not in hourly_generation:
        raise ValueError("Hourly observations need a generation_power column.")
    index = hourly_generation.index
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None:
        raise ValueError("Hourly observations need timezone-aware timestamps.")
    if index.hasnans or not index.is_unique:
        raise ValueError("Observation timestamps must be present and unique.")
    index = index.tz_convert("UTC")
    if not (index == index.floor("1h")).all():
        raise ValueError("Use hourly observations with interval-ending timestamps.")
    generation_columns = ["generation_power"]
    for column in ["valid_samples", "coverage_fraction"]:
        if column in hourly_generation:
            generation_columns.append(column)
    generation = hourly_generation[generation_columns].copy()
    generation.index = index
    power = pd.to_numeric(generation["generation_power"], errors="coerce")
    generation["generation_power"] = power.where(np.isfinite(power) & (power >= 0))
    # An inner merge keeps only hours that appear in both tables.
    data = pd.merge(
        generation, weather_data,
        left_index=True, right_index=True, how="inner", validate="one_to_one",
    )
    # We need both a measured target and all three weather values to learn.
    return data.dropna(subset=["generation_power"] + weather_data.columns.tolist()).sort_index()


def split_chronologically(data, timezone="Europe/Andorra", test_fraction=0.2,
                          minimum_train_days=7, minimum_test_days=2):
    """Use whole later LOCAL days for testing; never shuffle time observations."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")
    for value in [minimum_train_days, minimum_test_days]:
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError("Training and testing day counts must be positive integers.")
    data = data.sort_index().copy()
    if not isinstance(data.index, pd.DatetimeIndex) or data.index.tz is None:
        raise ValueError("Training data needs timezone-aware timestamps.")
    if not data.index.is_unique or data.index.hasnans:
        raise ValueError("Training timestamps must be present and unique.")
    # An interval ending at midnight belongs to the day that just finished.
    local_dates = (data.index - pd.Timedelta(nanoseconds=1)).tz_convert(timezone).date
    days = sorted(set(local_dates))
    test_days = max(minimum_test_days, int(np.ceil(len(days) * test_fraction)))
    if len(days) - test_days < minimum_train_days:
        required_days = max(minimum_train_days + minimum_test_days,
                            int(np.ceil(minimum_train_days / (1 - test_fraction))))
        raise ValueError(
            f"Only {len(days)} usable local days. Need at least {required_days} "
            f"({minimum_train_days} training + {minimum_test_days} testing minimum; "
            f"test fraction {test_fraction:g}). Download more history."
        )
    # Use a date as the cutoff so hours from the same day stay together.
    first_test_day = days[-test_days]
    train = data[local_dates < first_test_day].copy()
    test = data[local_dates >= first_test_day].copy()
    return train, test
