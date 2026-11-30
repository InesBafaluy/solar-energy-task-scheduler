"""
energy_analysis.py
==================
Quality control and descriptive statistics of the solar installation of the Refugi de l'Illa.

WHAT THIS SCRIPT DOES
    1. Loads the file exported from the monitoring website (one measurement every 5 minutes).
    2. Checks the quality of the data: duplicates, missing values, useless columns, gaps in time,
       units, impossible values and extreme values.
    3. Computes descriptive statistics: average consumption, seasons, average day hour by hour,
       energy balance, battery level.
    4. Saves a clean version of the data and the charts.

HOW TO RUN IT
    Open the PROJECT FOLDER in VS Code (File > Open Folder > solar-energy-task-scheduler),
    then open this file and click "Run Python File" (the triangle at the top right).
    All the paths below start from the project folder.

WHAT IT CREATES
    data/private/energy_clean.csv     clean 5-minute data (private: never pushed to GitHub)
    data/private/energy_daily.csv     one row per day (private)
    data/private/season_summary.csv   key figures by season (private)
    outputs/*.png                     the charts, as images

COURSE NOTEBOOKS USED
    01 Intro, 03 Objects and references, 04 Slicing and NumPy, 05 Control flow, 07 Functions,
    08 Coding rules, 09 Pandas, 09 XTRA Tidy data. Each step below names the notebook it comes from.
"""

import os                          # course 01: module to work with files and folders
import numpy as np                 # course 04: numerical computing (np.nan, np.corrcoef)
import pandas as pd                # course 09: data tables (DataFrame)
import matplotlib.pyplot as plt    # course 09: charts

pd.options.display.width = 120         # print wide tables on one line in the terminal (pandas options)
pd.options.display.max_columns = 20    # show up to 20 columns when printing a table


# =====================================================================================
# 0. SETTINGS
# Every choice is written ONCE here, as a named constant with its unit (course 08, coding rules).
# To change a threshold, change it here and run the script again.
# =====================================================================================

# --- Files and folders (paths start from the project folder) ---
DATA_PATH = 'data/private/energy.csv'      # raw file exported from the monitoring website
PRIVATE_DIR = 'data/private/'              # folder for the clean data (it is in .gitignore)
FIGURES_DIR = 'outputs/'                   # folder for the chart images (can go on GitHub)

# --- Quality control ---
STEP_MINUTES = 5                           # the website records one measurement every 5 minutes
POINTS_PER_DAY = 24 * 60 // STEP_MINUTES   # so a complete day has 24 x 60 / 5 = 288 measurements
MAX_MISSING_SHARE = 0.5                    # a column with more than 50 % of missing values is dropped
REDUNDANCY_CORRELATION = 0.95              # two columns correlated above 0.95 carry the same information
SAME_INSTANT_COLUMNS = ['timestamp_local', 'timeStamp']   # same instant as timestamp_utc, in other formats
COMPUTED_INDICATORS = ['generationRatio', 'gridRatio', 'chargeRatio', 'consumptionRatio',
                       'purchaseRatio', 'consumptionDischargeRatio', 'pr', 'cpr',
                       'fullPowerHours', 'theoreticalGeneration']   # indicators computed by the website
LOCAL_TIMEZONE = 'Europe/Andorra'          # time zone of the shelter
NIGHT_START_HOUR = 22                      # from 22:00 ...
NIGHT_END_HOUR = 5                         # ... until 5:59 (local time) the sun is always down in Andorra
NIGHT_TOLERANCE_KW = 0.05                  # more than 50 W of solar production at night is impossible

# --- Statistics ---
MIN_POINTS_PER_HOUR = 6                    # an hour is usable if it has at least 6 of its 12 measurements
MIN_HOURS_PER_DAY = 20                     # a day is usable if it has at least 20 usable hours out of 24
LOW_SOC_PERCENT = 20                       # below 20 % the battery is considered low
SEASON_OF_MONTH = {12: 'Winter', 1: 'Winter', 2: 'Winter',
                   3: 'Spring', 4: 'Spring', 5: 'Spring',
                   6: 'Summer', 7: 'Summer', 8: 'Summer',
                   9: 'Autumn', 10: 'Autumn', 11: 'Autumn'}   # month number -> meteorological season
SEASON_ORDER = ['Winter', 'Spring', 'Summer', 'Autumn']      # order of the seasons in tables and charts


# =====================================================================================
# Two small functions used everywhere (course 07, functions)
# =====================================================================================

def print_title(title):
    """Print a visible title in the terminal, so that the results are easy to find."""
    print()                                # empty line
    print('=' * 80)                        # a line of 80 '=' characters (course 01: 5 * '-' = '-----')
    print(title)
    print('=' * 80)


def save_chart(file_name):
    """Save the current chart as a PNG image in the outputs folder, then close it."""
    plt.savefig(FIGURES_DIR + file_name, dpi=150, bbox_inches='tight')   # dpi = image quality, tight = no white border
    plt.close()                                                          # close the chart to free the memory
    print('Chart saved:', FIGURES_DIR + file_name)


# =====================================================================================
# 1. LOAD THE DATA (course 09 Pandas: pd.read_table with a delimiter)
# =====================================================================================
print_title('1. LOAD THE DATA')

# Stop with a clear message if the file is not found (course 01: errors; course 05: if).
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError('The file ' + DATA_PATH + ' was not found. '
                            'Open the PROJECT folder in VS Code (File > Open Folder) and run the script again, '
                            'and check that energy.csv is in data/private/.')

# Create the outputs folder if it does not exist yet (course 01: module os).
if not os.path.exists(FIGURES_DIR):
    os.mkdir(FIGURES_DIR)

df_raw = pd.read_table(DATA_PATH, delimiter=',')   # read the CSV file: the columns are separated by commas
print('Rows, columns:', df_raw.shape)              # .shape = (number of rows, number of columns)
print(df_raw.head())                               # the first 5 rows


# =====================================================================================
# 2. QUALITY CONTROL
# We follow the cleaning list of course notebook 09 XTRA Tidy data ("After tidying... cleaning"):
# parse the dates, understand the missing values, check consistency, describe the data, look at it.
# Our table is already "tidy": each variable is a column and each measurement is a row.
# =====================================================================================

# -------------------------------------------------------------------------------------
# 2.1 Duplicates (course 09: drop_duplicates; course 01: len)
# Two kinds: rows that are entirely identical, and two rows for the same instant.
# -------------------------------------------------------------------------------------
print_title('2.1 DUPLICATES')

n_identical_rows = len(df_raw) - len(df_raw.drop_duplicates())                         # rows identical to another row
n_repeated_times = len(df_raw) - len(df_raw.drop_duplicates(subset='timestamp_utc'))   # instants measured twice
print('Identical rows:', n_identical_rows)
print('Repeated times:', n_repeated_times)

# Keep only one row per instant. If there is no duplicate, nothing changes.
# drop_duplicates returns a NEW table (inplace=False by default), so we store it in df (course 09).
df = df_raw.drop_duplicates(subset='timestamp_utc')
print('Rows kept:', len(df))

# -------------------------------------------------------------------------------------
# 2.2 Missing values and number of distinct values in each column (course 09: isna, nunique)
# A column full of NaN, or with one single value, tells us nothing.
# -------------------------------------------------------------------------------------
print_title('2.2 MISSING VALUES AND DISTINCT VALUES PER COLUMN')

missing_share = df.isna().mean()     # isna() gives True where a value is missing; the mean of True/False = share of True
n_unique = df.nunique()              # number of different values in each column (NaN are not counted)

column_summary = pd.DataFrame({'missing (%)': (missing_share * 100).round(1),
                               'distinct values': n_unique})          # a table with one row per column
print(column_summary.sort_values('missing (%)', ascending=False))     # emptiest columns first

# -------------------------------------------------------------------------------------
# 2.3 Which columns do we keep? (course 05: for, if/elif; course 03: dictionary)
# Four rules. For every dropped column we write down the reason, so that we can explain it.
#   Rule 1: more than 50 % of missing values.
#   Rule 2: constant column (one single value): it gives no information.
#   Rule 3: same instant as timestamp_utc, written in another format.
#   Rule 4: indicator computed by the website: we recompute what we need ourselves.
# -------------------------------------------------------------------------------------
print_title('2.3 COLUMNS TO DROP')

drop_reason = {}                                   # empty dictionary: column name -> reason for dropping it
for col in df.columns:                             # look at the columns one by one
    if missing_share[col] > MAX_MISSING_SHARE:     # rule 1
        drop_reason[col] = 'more than ' + str(int(MAX_MISSING_SHARE * 100)) + ' % missing'
    elif n_unique[col] <= 1:                       # rule 2
        drop_reason[col] = 'constant (one single value)'
    elif col in SAME_INSTANT_COLUMNS:              # rule 3
        drop_reason[col] = 'same instant as timestamp_utc'
    elif col in COMPUTED_INDICATORS:               # rule 4
        drop_reason[col] = 'indicator computed by the monitoring website'

# Special case: chargePower and dischargePower are only partly filled.
# Our guess: they are filled only when the battery charges (or discharges), and batteryPower already
# contains the same information. We check it with the correlation coefficient, on the rows where both
# columns have a value. A coefficient close to 1 or -1 means that the two columns vary together.
# np.corrcoef (course 04, NumPy statistics) returns a 2 x 2 matrix: the value we want is in row 0, column 1.
for col in ['chargePower', 'dischargePower']:
    both_filled = df[[col, 'batteryPower']].dropna()                                 # keep the rows where both have a value
    correlation = np.corrcoef(both_filled[col], both_filled['batteryPower'])[0, 1]   # between -1 and 1
    print(col, ': filled on', len(both_filled), 'rows, correlation with batteryPower =', round(correlation, 3))
    if abs(correlation) > REDUNDANCY_CORRELATION and col not in drop_reason:
        drop_reason[col] = 'same information as batteryPower'

print(len(drop_reason), 'columns dropped out of', len(df.columns), ':')
for col in drop_reason:                            # print each dropped column with its reason
    print('   ', col, '->', drop_reason[col])

# drop returns a new table, so we store it again in df (course 09: drop and inplace).
df = df.drop(columns=list(drop_reason))            # list(dictionary) = the list of its keys (the column names)
print('Columns kept:', list(df.columns))

# -------------------------------------------------------------------------------------
# 2.4 Dates and gaps in time (course 09: to_datetime, .dt.hour, .dt.month, map, shift, groupby)
# timestamp_utc is text. We convert it into real dates. We keep UTC time for the computations
# (no hour is repeated when the clocks change in October) and we add the local time of Andorra
# (UTC+1 in winter, UTC+2 in summer) for everything the keeper reads: date, hour, month.
# -------------------------------------------------------------------------------------
print_title('2.4 DATES AND GAPS IN TIME')

df['time_utc'] = pd.to_datetime(df['timestamp_utc'])              # text -> date and time (UTC)
# Not in the course: tz_convert changes the time zone. Same instant, but on the clock of Andorra.
df['time_local'] = df['time_utc'].dt.tz_convert(LOCAL_TIMEZONE)
df = df.drop(columns=['timestamp_utc'])                           # the text version is not needed any more
df = df.sort_values('time_utc')                                   # chronological order
df = df.reset_index(drop=True)                                    # row numbers 0, 1, 2... in this new order

# Helper columns, all in local time.
local_text = df['time_local'].astype('str')                       # course 09 XTRA: astype('str') -> '2025-01-21 09:45:00+01:00'
df['date'] = pd.to_datetime(local_text.str[:10])                  # course 04 slicing: the first 10 characters = the day
df['month'] = local_text.str[:7]                                  # the first 7 characters = the month, '2025-01'
df['hour'] = df['time_local'].dt.hour                             # hour of the day, from 0 to 23
df['season'] = df['time_local'].dt.month.map(SEASON_OF_MONTH)     # month number -> season, with the dictionary

print('First measurement:', df['time_local'].iloc[0])             # iloc[0] = first row
print('Last measurement: ', df['time_local'].iloc[-1])            # iloc[-1] = last row

# How many measurements are missing?
# We build the complete list of instants, every 5 minutes, between the first and the last measurement.
# Not in the course: pd.date_range is like numpy.arange, but for dates.
expected_times = pd.date_range(df['time_utc'].iloc[0], df['time_utc'].iloc[-1], freq=str(STEP_MINUTES) + 'min')
n_missing = len(expected_times) - len(df)
print('Expected measurements:', len(expected_times))
print('Missing measurements: ', n_missing, '(' + str(round(n_missing / len(expected_times) * 100, 1)) + ' %)')

# Time between two consecutive measurements. shift(1) moves the column down by one row,
# so each row is compared with the previous one (course 09 cheat sheet: shift).
df['gap_before'] = df['time_utc'] - df['time_utc'].shift(1)
print('Most frequent time steps (5 min = normal, 10 min = one missing measurement...):')
print(df['gap_before'].value_counts().head())                     # value_counts = how many times each step appears

print('The 5 longest interruptions (time_local = when the data starts again):')
print(df.sort_values('gap_before', ascending=False).head(5)[['time_local', 'gap_before']])

# Coverage of each day: number of measurements / 288 (course 09: groupby with as_index=False, size).
coverage = df.groupby('date', as_index=False).size()               # columns: date, size
coverage['coverage_pct'] = coverage['size'] / POINTS_PER_DAY * 100 # 100 % = the 288 measurements of the day

plt.figure(figsize=(12, 4))                                        # new chart, 12 x 4 inches
plt.bar(coverage['date'], coverage['coverage_pct'], width=1, color='steelblue')   # one bar per day
plt.ylim(0, 110)                                                   # vertical axis from 0 to 110 %
plt.xlabel('day')
plt.ylabel('measurements available (%)')
plt.title('Data coverage, day by day (no bar = no data at all that day)')
save_chart('01_data_coverage_per_day.png')

# -------------------------------------------------------------------------------------
# 2.5 Units (course 05: if/else; course 09: multiply a column by a number, as in exercise 1; rename)
# The file does not say if the powers are in W or in kW. A mountain-shelter installation is a few kW,
# so a maximum above 100 can only be in W. We convert everything into kW and give clear names.
# -------------------------------------------------------------------------------------
print_title('2.5 UNITS')

max_power = df[['generationPower', 'consumptionPower']].max().max()   # largest value of the two columns
if max_power > 100:
    power_to_kw = 1 / 1000                                             # values are in W: divide by 1000
    print('Maximum =', max_power, '-> the powers are in W, converted into kW')
else:
    power_to_kw = 1                                                    # values are already in kW
    print('Maximum =', max_power, '-> the powers are already in kW')

for col in ['generationPower', 'consumptionPower', 'batteryPower', 'chargePower', 'dischargePower']:
    if col in df.columns:                                              # some of them may have been dropped in 2.3
        df[col] = df[col] * power_to_kw

df = df.rename(columns={'generationPower': 'generation_kw',
                        'consumptionPower': 'consumption_kw',
                        'batteryPower': 'battery_kw',
                        'chargePower': 'charge_kw',
                        'dischargePower': 'discharge_kw',
                        'batterySOC': 'battery_soc_pct'})              # clear names, with the unit
print(df.head())

# -------------------------------------------------------------------------------------
# 2.6 Impossible values (course 04: boolean arrays; course 01: comparison operators; course 09: loc)
# Physical rules. A wrong value comes from the sensor: we replace it by NaN (np.nan) and we keep the row,
# because the other columns of that row are fine.
# df.loc[rows, column] = np.nan works like a[a > 0.5] = 1 in course 04.
# -------------------------------------------------------------------------------------
print_title('2.6 IMPOSSIBLE VALUES (replaced by NaN)')

# Rule A: solar production cannot be negative.
wrong = df['generation_kw'] < 0                                        # True on the wrong rows
print('Negative production:', wrong.sum(), 'values')                   # sum of True = number of True
df.loc[wrong, 'generation_kw'] = np.nan

# Rule B: no solar production at night. | means "or" (course 01), & means "and".
is_night = (df['hour'] >= NIGHT_START_HOUR) | (df['hour'] <= NIGHT_END_HOUR)
wrong = is_night & (df['generation_kw'] > NIGHT_TOLERANCE_KW)
print('Production at night:', wrong.sum(), 'values')
df.loc[wrong, 'generation_kw'] = np.nan

# Rule C: consumption cannot be negative.
wrong = df['consumption_kw'] < 0
print('Negative consumption:', wrong.sum(), 'values')
df.loc[wrong, 'consumption_kw'] = np.nan

# Rule D: the battery level (SOC, state of charge) is between 0 and 100 %.
wrong = (df['battery_soc_pct'] < 0) | (df['battery_soc_pct'] > 100)
print('Battery level outside 0-100 %:', wrong.sum(), 'values')
df.loc[wrong, 'battery_soc_pct'] = np.nan

# -------------------------------------------------------------------------------------
# 2.7 Extreme values (course 05: for loops; course 04: boolean arrays; course 09 cheat sheet: quantile)
# A value can be possible but unusual. Tukey's rule: a value is extreme if it is above
# Q3 + 1.5 x (Q3 - Q1), where Q1 and Q3 are the first and third quartiles.
# Consumption depends a lot on the season and on the hour, so we compute the quartiles separately for
# each season AND each hour: 8 pm in summer is compared with 8 pm in summer, not with 3 am in winter.
# We only FLAG these values and we keep them: a kettle or a pump really creates short peaks.
# -------------------------------------------------------------------------------------
print_title('2.7 EXTREME VALUES (flagged, kept)')

df['is_extreme'] = False                                          # start with "not extreme" everywhere
for season in SEASON_ORDER:                                       # 4 seasons ...
    for hour in range(24):                                        # ... x 24 hours = 96 groups
        rows = (df['season'] == season) & (df['hour'] == hour)    # the measurements of this group
        q1 = df.loc[rows, 'consumption_kw'].quantile(0.25)        # first quartile of the group
        q3 = df.loc[rows, 'consumption_kw'].quantile(0.75)        # third quartile of the group
        upper_limit = q3 + 1.5 * (q3 - q1)                        # Tukey's upper limit
        df.loc[rows & (df['consumption_kw'] > upper_limit), 'is_extreme'] = True

n_extreme = df['is_extreme'].sum()
print(n_extreme, 'extreme consumption values (' + str(round(n_extreme / len(df) * 100, 2)) + ' % of the measurements)')
print('The 10 highest:')
print(df[df['is_extreme']].sort_values('consumption_kw', ascending=False).head(10)[['time_local', 'consumption_kw']])

# Box plot: one box per hour. The box goes from Q1 to Q3, the line inside is the median,
# and the circles are the extreme values.
df.boxplot(column='consumption_kw', by='hour', figsize=(14, 5))   # pandas draws one box per value of 'hour'
plt.suptitle('')                                                  # remove the automatic title added by pandas
plt.title('Consumption by hour of the day (circles = extreme values)')
plt.xlabel('hour (local time)')
plt.ylabel('consumption (kW)')
save_chart('02_consumption_by_hour_boxplot.png')


# =====================================================================================
# 3. DESCRIPTIVE STATISTICS
# =====================================================================================

# -------------------------------------------------------------------------------------
# 3.1 Overview (course 09: describe)
# The measurements include the nights: the mean production is an average over 24 hours,
# and the median production is close to 0 because half of the measurements are at night.
# -------------------------------------------------------------------------------------
print_title('3.1 OVERVIEW OF THE CLEAN MEASUREMENTS')
print(df[['generation_kw', 'consumption_kw', 'battery_soc_pct']].describe().round(3))

# -------------------------------------------------------------------------------------
# 3.2 From power (kW) to energy (kWh) (course 09: groupby + agg, as_index=False, rename, merge)
# Power is a flow at one instant. Energy is what is produced or used over a period.
# The MEAN POWER over one hour, in kW, is the ENERGY of that hour, in kWh.
#   Step 1: mean power of each hour -> energy of each hour, if the hour has at least 6 of its 12 measurements.
#   Step 2: mean of the hours of a day x 24 -> energy of the day, if the day has at least 20 usable hours.
# Why not simply add all the measurements? Because about 20 % of them are missing: the sum would be too low.
# The mean is not affected by the missing measurements.
# -------------------------------------------------------------------------------------
print_title('3.2 ENERGY PER DAY')

# Step 1: one row per day and per hour. agg applies one function to each column (course 09).
# 'count' on time_utc counts the measurements of the hour.
hourly = df.groupby(['date', 'hour'], as_index=False).agg({'generation_kw': 'mean',
                                                           'consumption_kw': 'mean',
                                                           'time_utc': 'count'})
hourly = hourly.rename(columns={'time_utc': 'n_points'})
hourly = hourly[hourly['n_points'] >= MIN_POINTS_PER_HOUR]       # keep only the well-measured hours

# Step 2: one row per day. 'count' on hour counts the usable hours of the day.
daily = hourly.groupby('date', as_index=False).agg({'generation_kw': 'mean',
                                                    'consumption_kw': 'mean',
                                                    'hour': 'count'})
daily = daily.rename(columns={'hour': 'n_hours'})
daily = daily[daily['n_hours'] >= MIN_HOURS_PER_DAY]             # keep only the well-measured days
daily['generation_kwh'] = daily['generation_kw'] * 24            # mean hour x 24 hours = energy of the day (kWh)
daily['consumption_kwh'] = daily['consumption_kw'] * 24
daily = daily.drop(columns=['generation_kw', 'consumption_kw'])  # the hourly means are not needed any more

# Lowest battery level of each day, added to the daily table with merge (course 09, section 6).
soc_min = df.groupby('date', as_index=False).agg({'battery_soc_pct': 'min'})
soc_min = soc_min.rename(columns={'battery_soc_pct': 'soc_min_pct'})
daily = pd.merge(daily, soc_min, how='left', on='date')          # 'left' keeps every row of daily

daily['balance_kwh'] = daily['generation_kwh'] - daily['consumption_kwh']   # > 0: more produced than consumed
daily['deficit'] = daily['balance_kwh'] < 0                                 # True when consumption > production
daily['season'] = daily['date'].dt.month.map(SEASON_OF_MONTH)               # season of each day
daily['month'] = daily['date'].astype('str').str[:7]                        # '2025-01'
# Not in the course: dt.dayofweek gives the day of the week (0 = Monday ... 5 = Saturday, 6 = Sunday).
daily['weekend'] = daily['date'].dt.dayofweek >= 5

print('Usable days:', len(daily), 'out of', df['date'].nunique(), 'days with at least one measurement')
print(daily.head())

# -------------------------------------------------------------------------------------
# 3.3 Average consumption (course 09: mean, describe; plot.hist)
# -------------------------------------------------------------------------------------
print_title('3.3 AVERAGE CONSUMPTION')

print('Mean consumption power over the whole period:', round(df['consumption_kw'].mean(), 3), 'kW')
print('Energy consumed per day (kWh):')
print(daily['consumption_kwh'].describe().round(2))      # count, mean, std, min, quartiles, max

daily['consumption_kwh'].plot.hist(bins=30, figsize=(8, 4), color='darkorange')   # 30 bars
plt.xlabel('energy consumed in one day (kWh)')
plt.ylabel('number of days')
plt.title('How much does the shelter consume per day?')
save_chart('03_daily_consumption_histogram.png')

# -------------------------------------------------------------------------------------
# 3.4 Consumption and production by season and by month (course 09: groupby + agg, loc, plot.bar)
# Seasons are meteorological (winter = December to February). Some seasons are covered twice
# by the data and others only once, so we compare AVERAGES PER DAY, never totals.
# -------------------------------------------------------------------------------------
print_title('3.4 BY SEASON AND BY MONTH')

by_season = daily.groupby('season').agg({'consumption_kwh': 'mean',   # mean energy per day
                                         'generation_kwh': 'mean',
                                         'balance_kwh': 'mean',
                                         'deficit': 'mean',            # mean of True/False = share of deficit days
                                         'date': 'count'})             # number of days behind each mean
by_season = by_season.rename(columns={'deficit': 'deficit_days_pct', 'date': 'n_days'})
by_season['deficit_days_pct'] = by_season['deficit_days_pct'] * 100   # share -> percentage
by_season = by_season.loc[SEASON_ORDER].round(2)                      # seasons in calendar order (groupby sorts them alphabetically)
print(by_season)

by_season[['consumption_kwh', 'generation_kwh']].plot.bar(figsize=(8, 4), color=['darkorange', 'gold'])
plt.legend(['consumption', 'production'])
plt.xticks(rotation=0)                                                 # season names written horizontally
plt.xlabel('')
plt.ylabel('kWh per day (mean)')
plt.title('Average daily consumption and production by season')
save_chart('04_consumption_production_by_season.png')

by_month = daily.groupby('month').agg({'consumption_kwh': 'mean', 'generation_kwh': 'mean'})
print(by_month.round(2))

by_month.plot.bar(figsize=(12, 4), color=['darkorange', 'gold'])
plt.legend(['consumption', 'production'])
plt.xticks(rotation=45)
plt.xlabel('month')
plt.ylabel('kWh per day (mean)')
plt.title('Average daily consumption and production, month by month')
save_chart('05_consumption_production_by_month.png')

# -------------------------------------------------------------------------------------
# 3.5 Weekdays and weekends (course 09: groupby on two columns)
# Hikers come mostly at weekends: does the consumption change?
# -------------------------------------------------------------------------------------
print_title('3.5 WEEKDAYS (weekend = False) AND WEEKENDS (weekend = True), kWh per day')
print(daily.groupby(['season', 'weekend']).agg({'consumption_kwh': 'mean'}).round(2))

# -------------------------------------------------------------------------------------
# 3.6 Average day, hour by hour (course 09: groupby + agg; course 05: for loop; plt.plot)
# The most useful result for the task scheduler: at which hours does the sun produce more than the
# shelter consumes? These are the best hours for the tasks that need a lot of electricity.
# One chart per season, all with the same vertical scale so that they can be compared.
# -------------------------------------------------------------------------------------
print_title('3.6 AVERAGE DAY, HOUR BY HOUR')

profile = df.groupby(['season', 'hour'], as_index=False).agg({'generation_kw': 'mean',
                                                              'consumption_kw': 'mean'})
profile['surplus_kw'] = profile['generation_kw'] - profile['consumption_kw']        # > 0: solar surplus
y_max = profile[['generation_kw', 'consumption_kw']].max().max() * 1.1              # same scale for the 4 charts

for season in SEASON_ORDER:
    season_profile = profile[profile['season'] == season]                            # the 24 rows of this season
    surplus_hours = list(season_profile[season_profile['surplus_kw'] > 0]['hour'])   # hours with a solar surplus
    print(season, ': production above consumption at', surplus_hours)

    plt.figure(figsize=(8, 4))
    plt.plot(season_profile['hour'], season_profile['generation_kw'], color='gold', label='production')
    plt.plot(season_profile['hour'], season_profile['consumption_kw'], color='darkorange', label='consumption')
    plt.ylim(0, y_max)
    plt.xlabel('hour (local time)')
    plt.ylabel('mean power (kW)')
    plt.title('Average day in ' + season)
    plt.legend()
    save_chart('06_average_day_' + season.lower() + '.png')                         # e.g. 06_average_day_winter.png

# -------------------------------------------------------------------------------------
# 3.7 Energy balance: days in deficit (course 05: for loop; plt.scatter)
# A day is in deficit when the shelter consumes more than the panels produce: the battery fills the gap.
# On the chart, each point is one day; the points above the dashed line are days in deficit.
# Important: the grid columns are empty, so the shelter is most likely not connected to the grid.
# Then the panels stop producing when the battery is full: the measured production is what could be
# used, and the real solar potential is higher.
# -------------------------------------------------------------------------------------
print_title('3.7 DAYS IN DEFICIT (%)')
print(by_season['deficit_days_pct'])

plt.figure(figsize=(7, 6))
for season in SEASON_ORDER:
    season_days = daily[daily['season'] == season]
    plt.scatter(season_days['generation_kwh'], season_days['consumption_kwh'], s=12, label=season)
axis_max = daily[['generation_kwh', 'consumption_kwh']].max().max()
plt.plot([0, axis_max], [0, axis_max], color='grey', linestyle='--', label='production = consumption')
plt.xlabel('production (kWh per day)')
plt.ylabel('consumption (kWh per day)')
plt.title('Each day: production against consumption')
plt.legend()
save_chart('07_daily_balance.png')

# -------------------------------------------------------------------------------------
# 3.8 Battery (course 03: copy; course 09: dropna, groupby + agg)
# -------------------------------------------------------------------------------------
print_title('3.8 BATTERY')

soc = df.dropna(subset=['battery_soc_pct']).copy()            # rows with a battery level; .copy() = a real copy (course 03)
soc['low_soc'] = soc['battery_soc_pct'] < LOW_SOC_PERCENT     # True when the battery is low

battery_by_season = soc.groupby('season').agg({'battery_soc_pct': 'mean', 'low_soc': 'mean'})
battery_by_season['low_soc'] = battery_by_season['low_soc'] * 100                       # share of time -> %
battery_by_season['soc_min_pct'] = daily.groupby('season').agg({'soc_min_pct': 'mean'})['soc_min_pct']
battery_by_season = battery_by_season.rename(columns={'battery_soc_pct': 'mean level (%)',
                                                      'low_soc': 'time below ' + str(LOW_SOC_PERCENT) + ' % (%)',
                                                      'soc_min_pct': 'mean daily minimum (%)'})
print(battery_by_season.loc[SEASON_ORDER].round(1))

soc_profile = soc.groupby(['season', 'hour'], as_index=False).agg({'battery_soc_pct': 'mean'})
plt.figure(figsize=(8, 4))
for season in SEASON_ORDER:
    season_soc = soc_profile[soc_profile['season'] == season]
    plt.plot(season_soc['hour'], season_soc['battery_soc_pct'], label=season)
plt.xlabel('hour (local time)')
plt.ylabel('mean battery level (%)')
plt.title('Battery level over an average day')
plt.legend()
save_chart('08_battery_level_by_hour.png')

# -------------------------------------------------------------------------------------
# 3.9 Key figures (course 01: print with several arguments, round; course 09: loc, idxmin)
# -------------------------------------------------------------------------------------
print_title('3.9 KEY FIGURES')

soc_by_hour = soc.groupby('hour').agg({'battery_soc_pct': 'mean'})['battery_soc_pct']   # mean level for each hour
print('Usable days analysed:', len(daily))
print('Average consumption:', round(daily['consumption_kwh'].mean(), 2), 'kWh per day')
print('Average production: ', round(daily['generation_kwh'].mean(), 2), 'kWh per day')
for season in SEASON_ORDER:
    print('  ', season, ': consumption', by_season.loc[season, 'consumption_kwh'], 'kWh/day,',
          'production', by_season.loc[season, 'generation_kwh'], 'kWh/day,',
          'days in deficit', by_season.loc[season, 'deficit_days_pct'], '%')
print('Battery: lowest on average at', soc_by_hour.idxmin(), 'h; below', LOW_SOC_PERCENT, '% during',
      round(soc['low_soc'].mean() * 100, 1), '% of the time')


# =====================================================================================
# 4. SAVE THE CLEAN DATA (course 09: drop, to_csv is the counterpart of read_csv; course 07: list comprehension)
# The CSV files go to data/private/ (never pushed to GitHub). The charts are already in outputs/.
# =====================================================================================
print_title('4. FILES CREATED')

helper_columns = ['date', 'month', 'hour', 'season', 'gap_before', 'is_extreme']   # only needed inside this script
clean = df.drop(columns=helper_columns)
time_columns = ['time_utc', 'time_local']
clean = clean[time_columns + [col for col in clean.columns if col not in time_columns]]   # time columns first

clean.to_csv(PRIVATE_DIR + 'energy_clean.csv', index=False)        # index=False: do not write the row numbers
daily.to_csv(PRIVATE_DIR + 'energy_daily.csv', index=False)
by_season.to_csv(PRIVATE_DIR + 'season_summary.csv')               # here the index is the season: we keep it

print('Clean data:', clean.shape[0], 'rows, columns', list(clean.columns))
print('Saved in', PRIVATE_DIR, ': energy_clean.csv, energy_daily.csv, season_summary.csv')
print('Charts in', FIGURES_DIR, ':', sorted(os.listdir(FIGURES_DIR)))   # os.listdir: course 01, exercise 1.7
