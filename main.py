"""Plan one local day at the shelter: python main.py 2026-12-01"""

import sys

import pandas as pd

import config
from src.collect_data.get_weather import get_weather_forecast, get_weather_history
from src.predict.data_preparation import prepare_generation, build_training_data
from src.predict.predictors_comparator import read_weather
from src.predict.predictor_models.gradient_boosting_predictor import fit_gradient_boosting, predict_gradient_boosting
from src.predict.scheduling_forecast import to_scheduler_forecast
from src.schedule import schedule

day = sys.argv[1] if len(sys.argv) > 1 else str((pd.Timestamp.now(tz=config.TIMEZONE) + pd.Timedelta(days=1)).date())
day_start = pd.Timestamp(day).tz_localize(config.TIMEZONE)

# 1. Weather of the day: forecast for coming days, history for past days
if day_start.date() > pd.Timestamp.now(tz=config.TIMEZONE).date():
    weather = get_weather_forecast(forecast_hours=96)
else:
    weather = get_weather_history(start_date=(day_start - pd.Timedelta(days=1)).date().isoformat(),
                                  end_date=day_start.date().isoformat())

# 2. Train on past measurements, then predict the day's solar production
plant_data = pd.read_csv(config.RAW_DATA_PATH, dtype={"station_id": str})
hourly, quality = prepare_generation(plant_data, config.SOURCE_POWER_UNIT)
training = build_training_data(hourly, read_weather(config.WEATHER_DATA_PATH))
model = fit_gradient_boosting(training[training.index < day_start], power_unit=quality["output_power_unit"])
predictions = predict_gradient_boosting(weather, model)

# 3. Base load: no function computes it yet, so a constant placeholder (kW)
base_load = pd.DataFrame({"base_load_kw": 0.5}, index=weather.index)

# 4. Convert to the scheduler format and save it where schedule.run reads it
forecast = to_scheduler_forecast(predictions, weather, base_load, day)
forecast.to_csv(f"data/sample/forecast_{day}.csv", index=False)

# 5. Build the agenda from our forecast
system, _, tasks = schedule.load_data(day)          # system.json + tasks.csv (+ the forecast file we just saved)
soc0 = float(sys.argv[2]) if len(sys.argv) > 2 else system["end_of_day_soc_target_kwh"]   # battery at 00:00 (kWh)

plan, gen, status = schedule.solve(system, forecast, tasks, soc0)
print(f"{day} | battery at 00:00: {soc0} kWh | solver: {status}")
agenda = schedule.build_agenda(tasks, plan)
hourly_check, problems = schedule.check(tasks, plan, gen, forecast, system, soc0)
schedule.save_results(agenda, hourly_check, day)
schedule.show(agenda, tasks, plan, gen, hourly_check, problems)