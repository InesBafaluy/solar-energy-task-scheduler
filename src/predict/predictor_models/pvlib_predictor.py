"""Predict solar power from weather and equipment with pvlib's physical models.

Unlike the learned models, this predictor needs no training and always returns
power in kW. All predictors use UTC timestamps marking the end of each interval.
"""

import numpy as np
import pandas as pd
import pvlib

import config
import src.predict.data_preparation as preparation


def prepare_weather(weather, interval_minutes=60):
    """Check Open-Meteo or pvlib weather and return a sorted copy in UTC."""
    # Accept the same table as the other models. Older calls that already
    # renamed the columns for pvlib still work, so we don't break the collector.
    column_names = {
        "shortwave_radiation": "ghi", "direct_normal_irradiance": "dni",
        "diffuse_radiation": "dhi", "temperature_2m": "temp_air",
        "wind_speed_10m": "wind_speed",
    }
    weather = preparation.normalize_weather_columns(weather).rename(columns=column_names)
    required_columns = ["ghi", "dni", "dhi", "temp_air", "wind_speed"]
    missing_columns = set(required_columns) - set(weather.columns)
    if missing_columns:
        raise ValueError(f"Missing weather columns: {missing_columns}")
    if weather.empty:
        raise ValueError("The weather data is empty.")
    if not isinstance(weather.index, pd.DatetimeIndex):
        raise ValueError("Weather must have a DatetimeIndex.")
    if weather.index.tz is None:
        raise ValueError("Weather timestamps must include a timezone.")
    if not weather.index.is_unique or weather.index.hasnans:
        raise ValueError("Weather timestamps must be present and unique.")

    # Copy before cleaning so this won't change another predictor's inputs.
    weather = weather.sort_index().copy()
    weather.index = weather.index.tz_convert("UTC")
    # Like the linear model, accept numeric text but reject missing, infinite
    # or impossible values. Negative air temperatures are fine at the shelter.
    for column in required_columns:
        weather[column] = pd.to_numeric(weather[column], errors="coerce")
    if not np.isfinite(weather[required_columns].to_numpy()).all():
        raise ValueError("Forecast weather contains missing or invalid values.")
    if (weather[["ghi", "dni", "dhi", "wind_speed"]] < 0).any().any():
        raise ValueError("Radiation and wind speed must be non-negative.")
    if interval_minutes not in (15, 60):
        raise ValueError("Choose interval_minutes=15 or 60.")

    # Match the linear model's clock grid: hours end at 13:00, not 13:17.
    # Missing hours or gaps between separately requested days can stay absent.
    interval = pd.Timedelta(minutes=interval_minutes)
    if not (weather.index == weather.index.floor(interval)).all():
        raise ValueError("Weather timestamps do not match the interval.")
    return weather


def get_equipment():
    """Check capacity settings and load the reference panel's response model."""
    required_settings = [
        config.LATITUDE, config.LONGITUDE, config.ALTITUDE_M,
        config.PANEL_TILT_DEG, config.PANEL_AZIMUTH_DEG,
        config.MODULE_DATABASE_NAME, config.INSTALLED_CAPACITY_KWP,
        config.INVERTER_AC_LIMIT_KW, config.INVERTER_NOMINAL_EFFICIENCY,
        config.INVERTER_STANDBY_W, config.NUMBER_OF_INVERTERS,
        config.TEMPERATURE_MODEL,
    ]
    if any(value is None for value in required_settings):
        raise ValueError("Fill in the missing installation settings.")
    for name in ["INSTALLED_CAPACITY_KWP", "INVERTER_AC_LIMIT_KW"]:
        value = getattr(config, name)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive.")
    if (not isinstance(config.NUMBER_OF_INVERTERS, int)
            or isinstance(config.NUMBER_OF_INVERTERS, bool)
            or config.NUMBER_OF_INVERTERS < 1):
        raise ValueError("NUMBER_OF_INVERTERS must be a positive integer.")
    efficiency = config.INVERTER_NOMINAL_EFFICIENCY
    if not np.isfinite(efficiency) or not 0 < efficiency <= 1:
        raise ValueError("INVERTER_NOMINAL_EFFICIENCY must be between 0 and 1.")
    if not np.isfinite(config.INVERTER_STANDBY_W) or config.INVERTER_STANDBY_W < 0:
        raise ValueError("INVERTER_STANDBY_W must be finite and non-negative.")

    # Only the panel response is borrowed from the example equipment.
    # The installation's size and AC limit come from the capacity settings.
    module = pvlib.pvsystem.retrieve_sam("SandiaMod")[config.MODULE_DATABASE_NAME]
    temperature_parameters = pvlib.temperature.TEMPERATURE_MODEL_PARAMETERS[
        "sapm"
    ][config.TEMPERATURE_MODEL]
    return module, temperature_parameters


def calculate_ac_power(weather, interval, module, temperature_parameters):
    """Follow sunlight through the panels and return the installation's AC watts."""
    # Use measured pressure if we have it; otherwise estimate it from height.
    if "pressure" in weather.columns:
        pressure = pd.to_numeric(weather["pressure"], errors="coerce")
        if not np.isfinite(pressure).all() or (pressure <= 0).any():
            raise ValueError("Invalid pressure values.")
    else:
        pressure = pvlib.atmosphere.alt2pres(config.ALTITUDE_M)

    # Radiation describes the interval that just ended. For an hour ending at
    # 13:00, calculate the sun's position at 12:30, halfway through that hour.
    calculation_times = weather.index - interval / 2
    solar_position = pvlib.solarposition.get_solarposition(
        time=calculation_times,
        latitude=config.LATITUDE,
        longitude=config.LONGITUDE,
        altitude=config.ALTITUDE_M,
        temperature=weather["temp_air"].to_numpy(),
        pressure=pressure.to_numpy() if isinstance(pressure, pd.Series) else pressure,
    )
    # pandas matches rows by their index. Put the interval-ending labels back
    # before combining the sun's position with the original weather columns.
    solar_position.index = weather.index
    zenith = solar_position["apparent_zenith"]
    azimuth = solar_position["azimuth"]
    relative_airmass = pvlib.atmosphere.get_relative_airmass(zenith)
    absolute_airmass = pvlib.atmosphere.get_absolute_airmass(relative_airmass, pressure)

    # Panel tilt and the sun's direction tell us how directly sunlight hits.
    incidence_angle = pvlib.irradiance.aoi(
        config.PANEL_TILT_DEG, config.PANEL_AZIMUTH_DEG, zenith, azimuth,
    )
    dni_extra = pvlib.irradiance.get_extra_radiation(calculation_times)
    dni_extra.index = weather.index
    # GHI is total radiation on a horizontal surface; DNI is the direct beam
    # and DHI is the scattered part. pvlib converts these to the tilted panel.
    irradiance = pvlib.irradiance.get_total_irradiance(
        surface_tilt=config.PANEL_TILT_DEG,
        surface_azimuth=config.PANEL_AZIMUTH_DEG,
        solar_zenith=zenith, solar_azimuth=azimuth,
        dni=weather["dni"], ghi=weather["ghi"], dhi=weather["dhi"],
        dni_extra=dni_extra, model="haydavies",
    )

    # A panel can get warmer than the surrounding air, which affects output.
    # ** unpacks the temperature settings dictionary into keyword arguments.
    cell_temperature = pvlib.temperature.sapm_cell(
        irradiance["poa_global"], weather["temp_air"], weather["wind_speed"],
        **temperature_parameters,
    )
    # Account for the angle and atmosphere before calculating one panel's DC.
    effective_irradiance = pvlib.pvsystem.sapm_effective_irradiance(
        irradiance["poa_direct"], irradiance["poa_diffuse"],
        absolute_airmass, incidence_angle, module,
    )
    dc = pvlib.pvsystem.sapm(effective_irradiance, cell_temperature, module)

    # Reference maximum-power current x voltage gives one panel's rated watts.
    # Scale its weather response to the whole array's configured DC capacity.
    reference_power_w = float(module["Impo"] * module["Vmpo"])
    installed_power_w = config.INSTALLED_CAPACITY_KWP * 1000
    dc_power_w = dc["p_mp"] * installed_power_w / reference_power_w
    dc_power_w = dc_power_w.where(weather["ghi"] > 0, 0)

    # Assume identical inverters sharing the total array capacity equally.
    # PVWatts clips at eta_nom x pdc0. Divide the AC rating by efficiency
    # to get its DC input rating in watts; this is not the array's DC capacity.
    efficiency = config.INVERTER_NOMINAL_EFFICIENCY
    inverter_dc_limit_w = config.INVERTER_AC_LIMIT_KW * 1000 / efficiency
    ac_w = pvlib.inverter.pvwatts(
        dc_power_w / config.NUMBER_OF_INVERTERS,
        pdc0=inverter_dc_limit_w, eta_inv_nom=efficiency,
    ) * config.NUMBER_OF_INVERTERS
    # Unknown standby defaults to zero; set its per-inverter watts in config.
    standby_w = config.INVERTER_STANDBY_W * config.NUMBER_OF_INVERTERS
    return ac_w.mask(ac_w <= 0, -standby_w)


def predict_pvlib(weather, interval_minutes=60):
    """Return UTC predictions with the same power columns as the learned models.

    Use Open-Meteo column names or ghi, dni, dhi (W/m²), temp_air (°C) and
    wind_speed (m/s), with optional pressure (Pa). Timestamps must be timezone
    aware and mark interval ends. Raw power includes signed inverter standby;
    generation_power and generation_kw are non-negative kW, energy is in kWh.
    Equipment settings come from config.py; no training or downloads are needed.
    """
    weather = prepare_weather(weather, interval_minutes)
    module, temperature_parameters = get_equipment()
    interval = pd.Timedelta(minutes=interval_minutes)
    ac_w = calculate_ac_power(weather, interval, module, temperature_parameters)

    # A missing prediction during sunlight means something went wrong.
    # Only fill missing values when GHI says there is no incoming sunlight.
    has_sunlight = weather["ghi"] > 0
    if not np.isfinite(ac_w.loc[has_sunlight]).all():
        raise ValueError("Missing or invalid predictions during sunlight hours.")
    ac_w = ac_w.copy()
    ac_w.loc[~has_sunlight] = ac_w.loc[~has_sunlight].fillna(0)

    # Work on whole columns, like in the array exercises. Keep negative AC
    # separately: the inverter can use a little power even during the night.
    watts_per_kw = 1000
    minutes_per_hour = 60
    raw_power = ac_w / watts_per_kw
    generation_power = raw_power.clip(lower=0)
    # Use the same zero-radiation rule as linear, random forest and boosting.
    generation_power.loc[~has_sunlight] = 0
    standby_kw = -ac_w.clip(upper=0) / watts_per_kw
    interval_hours = interval_minutes / minutes_per_hour
    # Energy = power × time: 1 kW for 15 minutes gives 0.25 kWh.
    predictions = pd.DataFrame({
        "raw_generation_power": raw_power,
        "generation_power": generation_power,
        "generation_kw": generation_power,
        "generation_kwh": generation_power * interval_hours,
        "inverter_standby_kwh": standby_kw * interval_hours,
    })
    predictions.index.name = "time"
    return predictions
