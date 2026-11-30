# cleandata.py
# Cleaning of the energy data of the Refugi de l'Illa.
# The raw file is the export of the Deye monitoring website : one row every 5 minutes, 31 columns.
#
# Input  : config.RAW_DATA_PATH    (data/private/energy.csv)
# Output : config.CLEAN_DATA_PATH  (data/private/energy_clean.csv)
#
# Run it from the project folder :  python src/analysis/cleandata.py

import os
import sys
import numpy as np
import pandas as pd

sys.path.append(os.getcwd())   # so that Python finds config.py in the project folder
import config

# The 5 columns we keep, with the new names we give them
USEFUL_COLUMNS = {'timestamp_utc': 'time',
                  'generationPower': 'generation_kw',
                  'consumptionPower': 'consumption_kw',
                  'batteryPower': 'battery_kw',
                  'batterySOC': 'battery_soc_pct'}

NIGHT_START_HOUR = 22      # from 22h to 5h59 the sun is always down in Andorra
NIGHT_END_HOUR = 5
NIGHT_TOLERANCE_KW = 0.05  # more than 50 W of solar production at night is a sensor error


## 1. Read the raw file
df = pd.read_table(config.RAW_DATA_PATH, delimiter=',')
print("Raw data (rows, columns) :", df.shape)


## 2. Look at the empty values of each column
print("------- % of empty values in each column -------")
print((df.isna().mean() * 100).round(1).sort_values(ascending=False))

empty_columns = list(df.columns[df.isna().all()])
print(len(empty_columns), "columns are completely empty, we drop them :", empty_columns)

# Among the other columns we only keep the time and the 4 real measurements :
#  - station_id and wirePower always have the same value, they give no information
#  - timestamp_local and timeStamp are the same instant as timestamp_utc, written differently
#  - chargePower and dischargePower are batteryPower cut in two (correlation = 1 with it)
#  - generationRatio is a ratio computed by the website, not a measurement
df = df[list(USEFUL_COLUMNS)]
df = df.rename(columns=USEFUL_COLUMNS)
print("Columns kept :", list(df.columns))


## 3. Remove the duplicates (two rows for the same instant)
n_before = len(df)
df = df.drop_duplicates(subset='time')
print("Duplicated rows removed :", n_before - len(df))


## 4. Keep only the rows with at most 2 empty values (same rule as the rest of the project)
# thresh = minimum number of filled values a row needs to be kept
n_before = len(df)
df = df.dropna(thresh=len(df.columns) - config.MAX_EMPTY_VALUES_PER_ROW)
print("Rows with too many empty values removed :", n_before - len(df))


## 5. Dates : the text becomes a real date, in the local time of Andorra
df['time'] = pd.to_datetime(df['time']).dt.tz_convert(config.TIMEZONE)
df = df.sort_values('time')

# How many measurements are missing between the first one and the last one ?
step = pd.Timedelta(minutes=config.SOURCE_INTERVAL_MINUTES)
n_expected = int((df['time'].iloc[-1] - df['time'].iloc[0]) / step) + 1
print("From", df['time'].iloc[0], "to", df['time'].iloc[-1])
print("Measurements expected :", n_expected, "/ present :", len(df),
      "/ missing :", round((1 - len(df) / n_expected) * 100, 1), "%")


## 6. Units : the website gives the powers in W, we want kW
for col in ['generation_kw', 'consumption_kw', 'battery_kw']:
    df[col] = df[col] / 1000
print("Highest production :", df['generation_kw'].max(), "kW")


## 7. Impossible values are replaced by NaN (the rest of the row is still good, so we keep it)
hour = df['time'].dt.hour
night = (hour >= NIGHT_START_HOUR) | (hour <= NIGHT_END_HOUR)
max_inverter_kw = config.INVERTER_AC_LIMIT_KW * config.NUMBER_OF_INVERTERS

# production : not negative, not more than the panels can give, nothing at night
wrong_production = ((df['generation_kw'] < 0)
                    | (df['generation_kw'] > config.INSTALLED_CAPACITY_KWP)
                    | (night & (df['generation_kw'] > NIGHT_TOLERANCE_KW)))
# consumption : not negative, not more than the inverter can give
wrong_consumption = (df['consumption_kw'] < 0) | (df['consumption_kw'] > max_inverter_kw)
# battery level : between 0 and 100 %
wrong_soc = (df['battery_soc_pct'] < 0) | (df['battery_soc_pct'] > 100)

print("Impossible values replaced by NaN : production", wrong_production.sum(),
      "/ consumption", wrong_consumption.sum(), "/ battery level", wrong_soc.sum())
df.loc[wrong_production, 'generation_kw'] = np.nan
df.loc[wrong_consumption, 'consumption_kw'] = np.nan
df.loc[wrong_soc, 'battery_soc_pct'] = np.nan


## 8. Save the clean file (it stays in data/private, it is never pushed on GitHub)
df.to_csv(config.CLEAN_DATA_PATH, index=False)
print("Clean data saved in", config.CLEAN_DATA_PATH, ":", len(df), "rows,", list(df.columns))
