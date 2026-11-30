# pvlib predictor

Run from this project folder with its Python environment:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

`predict_pvlib(weather, interval_minutes=60)` uses equipment settings from
`config.py` and pvlib's Sandia panel response/PVWatts inverter models. It needs no training and
does not download weather or plot results.

Like the learned predictors, it accepts Open-Meteo column names:
`shortwave_radiation`, `direct_normal_irradiance`, `diffuse_radiation`,
`temperature_2m` and `wind_speed_10m`. Radiation is in W/m², temperature in °C
and wind in m/s. The older pvlib names `ghi`, `dni`, `dhi`, `temp_air` and
`wind_speed` also work. Optional `pressure` is in Pa.

Use timezone-aware timestamps at the ends of hourly or 15-minute intervals.
The predictor returns UTC interval-ending timestamps; solar geometry is
calculated at each interval's midpoint. Inputs are copied before cleaning.
Missing, non-finite or negative radiation/wind values are rejected.

Outputs include `raw_generation_power` and `generation_power`, matching the
other predictors. Both are in kW here; raw power includes signed inverter standby.
`generation_kw` is the same as `generation_power`. `generation_kwh` and
`inverter_standby_kwh` are energy for the selected interval. Generation is
non-negative and zero at zero radiation; standby consumption remains separate.

The comparator uses the same test hours for every model, carries pressure
through when available, and only compares pvlib when observed units are confirmed
as kW. The reference panel response remains an example; the total DC array
capacity and per-inverter AC rating now come from config.py.


## Configured installation

The reference panel's DC output is normalized by its rated power and scaled to
INSTALLED_CAPACITY_KWP (62.5 kWp for the whole array). Identical inverters share
this capacity equally; it is not multiplied by NUMBER_OF_INVERTERS.
INVERTER_AC_LIMIT_KW is the AC limit per inverter (20 kW). The old example
wiring and ABB microinverter database entry are no longer used.

The generic PVWatts model converts DC to AC and clips output at that limit.
Its DC input rating is the AC rating divided by nominal efficiency; see the
[pvlib documentation](https://pvlib-python.readthedocs.io/en/stable/reference/generated/pvlib.inverter.pvwatts.html).
INVERTER_NOMINAL_EFFICIENCY = 0.96 is an assumption, not a measured Deye value.
INVERTER_STANDBY_W = 0 means unknown night consumption is not modelled.
Enter watts per inverter there when known. Panel technology, tilt and
orientation remain assumptions; capacity matching is not calibration.

## Preparing the scheduling forecast

Use src/predict/scheduling_forecast.py to combine any confirmed-kW prediction
with cloud cover and essential consumption. This keeps the same prediction
interface for comparison and lets all four models share one converter.

```python
from src.predict.predictor_models.pvlib_predictor import predict_pvlib
from src.predict.scheduling_forecast import to_scheduler_forecast

predictions = predict_pvlib(weather)
forecast = to_scheduler_forecast(predictions, weather, base_load, day="2026-12-01")
forecast.to_csv("data/private/forecast_2026-12-01.csv", index=False)
```

weather must include hourly cloud_cover (%) alongside the predictor inputs.
base_load is a separate table containing base_load_kw for essential consumption,
excluding the flexible tasks that scheduling adds. Include inverter standby in
that baseline if needed; the converter does not add it automatically.

All inputs use timezone-aware hourly interval ends. The prediction ending at
13:00 goes into the 12:00-13:00 scheduling slot; next midnight ends the final
hour of the chosen local day. The converter outputs exactly 24 rows and the
columns hour, cloud_cover_pct, pv_kw and base_load_kw, sorted by local hour.
It rejects unknown native units, missing/duplicate hours, sub-hourly inputs,
invalid values and 23/25-hour daylight-saving days.

Pass the result to solve(system, forecast, tasks, soc0) in
src/schedule/schedule.py. Its run() entry point still reads the sample scenario
CSVs; it does not automatically select this converted forecast. Real use needs
matching system limits, tasks and initial battery energy. Existing saved
predictions and comparison scores must be regenerated to use the updated model.
