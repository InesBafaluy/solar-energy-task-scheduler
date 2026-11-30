"""Convert any confirmed-kW predictor output into the scheduler's inputs."""

import numpy as np
import pandas as pd

import config


def select_day_values(data, column, interval_ends, label):
    """Align one numeric column to the selected day's hourly interval ends."""
    if column not in data:
        raise ValueError(f"{label} needs the {column} column.")
    if not isinstance(data.index, pd.DatetimeIndex) or data.index.tz is None:
        raise ValueError(f"{label} needs timezone-aware interval-ending timestamps.")
    if data.index.hasnans or not data.index.is_unique:
        raise ValueError(f"{label} timestamps must be present and unique.")
    data = data.copy()
    data.index = data.index.tz_convert("UTC")
    day_start = interval_ends[0] - pd.Timedelta(hours=1)
    selected = data.loc[(data.index > day_start) & (data.index <= interval_ends[-1])]
    if len(selected) != 24 or not selected.index.sort_values().equals(interval_ends):
        raise ValueError(f"{label} needs exactly 24 complete hourly intervals for this day.")
    values = pd.to_numeric(selected[column].reindex(interval_ends), errors="coerce")
    if not np.isfinite(values.to_numpy()).all() or (values < 0).any():
        raise ValueError(f"{label} values must be finite and non-negative.")
    return values.to_numpy()


def to_scheduler_forecast(predictions, weather, base_load, day, timezone=config.TIMEZONE):
    """Return hour, cloud_cover_pct, pv_kw and base_load_kw for one local day.

    All inputs are tables indexed by timezone-aware hourly interval ends.
    predictions needs generation_kw (native units are deliberately rejected),
    weather needs cloud_cover in percent, and base_load needs base_load_kw.
    Base load must exclude flexible tasks to be scheduled. Include inverter
    standby there if required; it is not added here to avoid double counting.
    Save with to_csv(..., index=False), or pass the returned table to solve.
    """
    local_start = pd.Timestamp(day)
    if pd.isna(local_start) or local_start.tzinfo is not None or local_start != local_start.normalize():
        raise ValueError("Choose a local calendar date, for example '2026-12-01'.")
    local_end = local_start + pd.Timedelta(days=1)
    start_utc = local_start.tz_localize(timezone).tz_convert("UTC")
    end_utc = local_end.tz_localize(timezone).tz_convert("UTC")
    if end_utc - start_utc != pd.Timedelta(hours=24):
        raise ValueError("The 24-hour scheduler cannot represent a daylight-saving day of 23 or 25 hours.")

    # The interval ending at 13:00 belongs to the slot starting at 12:00.
    # Include next midnight, which ends the selected day's final hour.
    interval_ends = pd.date_range(start_utc + pd.Timedelta(hours=1), end_utc, freq="h")
    pv_kw = select_day_values(predictions, "generation_kw", interval_ends, "Predictions")
    cloud_cover = select_day_values(weather, "cloud_cover", interval_ends, "Weather")
    base_kw = select_day_values(base_load, "base_load_kw", interval_ends, "Base load")
    if (cloud_cover > 100).any():
        raise ValueError("Cloud cover must be between 0 and 100 percent.")
    return pd.DataFrame({
        "hour": range(24), "cloud_cover_pct": cloud_cover,
        "pv_kw": pv_kw, "base_load_kw": base_kw,
    })
