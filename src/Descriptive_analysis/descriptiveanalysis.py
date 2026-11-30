# descriptiveanalysis.py
# Descriptive statistics of the clean energy data of the Refugi de l'Illa.
# It prints the results with a short explanation, saves the 8 charts in outputs/descriptive/
# and shows all of them at the end.
#
# Input : config.CLEAN_DATA_PATH, made by cleandata.py (run cleandata.py first)
# Run it from the project folder :  python src/analysis/descriptiveanalysis.py

import os
import sys
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(os.getcwd())   # so that Python finds config.py in the project folder
import config

pd.options.display.width = 120   # print the tables on one line in the terminal
pd.options.display.max_columns = 20

FIGURES_DIR = os.path.join(config.OUTPUT_DIR, 'descriptive')
POINTS_PER_HOUR = 60 // config.SOURCE_INTERVAL_MINUTES      # 12 measurements in one hour
SEASONS = {12: 'Winter', 1: 'Winter', 2: 'Winter', 3: 'Spring', 4: 'Spring', 5: 'Spring',
           6: 'Summer', 7: 'Summer', 8: 'Summer', 9: 'Autumn', 10: 'Autumn', 11: 'Autumn'}
SEASON_ORDER = ['Winter', 'Spring', 'Summer', 'Autumn']

os.makedirs(FIGURES_DIR, exist_ok=True)


def save_chart(file_name):
    """save the current chart as a png in outputs/descriptive (it is shown at the end)"""
    plt.savefig(os.path.join(FIGURES_DIR, file_name), dpi=120, bbox_inches='tight')
    print("Chart saved :", file_name)


## 1. Read the clean data and add the columns we need
df = pd.read_table(config.CLEAN_DATA_PATH, delimiter=',')
df['time'] = pd.to_datetime(df['time'], utc=True).dt.tz_convert(config.TIMEZONE)
df['date'] = pd.to_datetime(df['time'].dt.date)            # the day
df['hour'] = df['time'].dt.hour                            # 0 to 23
df['season'] = df['time'].dt.month.map(SEASONS)


## 2. The data : period and missing measurements
print("------- 1. The data -------")
print("One measurement every", config.SOURCE_INTERVAL_MINUTES, "minutes.",
      "After cleaning we have", len(df), "measurements, from", df['date'].min().strftime('%d/%m/%Y'),
      "to", df['date'].max().strftime('%d/%m/%Y'))

coverage = df.groupby('date', as_index=False).agg({'time': 'count'})
coverage['coverage_pct'] = coverage['time'] / (24 * POINTS_PER_HOUR) * 100   # 288 measurements = 100 %

plt.figure(figsize=(11, 3.5))
plt.bar(coverage['date'], coverage['coverage_pct'], width=1, color='steelblue')
plt.ylabel('measurements present (%)')
plt.title('Data coverage, day by day (no bar = no data that day)')
save_chart('01_data_coverage.png')


## 3. From power to energy
# The website gives a power (kW) at one instant. The mean power during one hour is the energy
# of that hour : 1 kW during 1 hour = 1 kWh. The energy of a day is the sum of its 24 hours.
# We keep the hours with at least half of their measurements, and only the days with their 24 hours.
df_h = df.groupby(['date', 'hour'], as_index=False).agg({'generation_kw': 'mean',
                                                         'consumption_kw': 'mean',
                                                         'time': 'count'})
df_h = df_h.rename(columns={'generation_kw': 'generation_kwh', 'consumption_kw': 'consumption_kwh',
                            'time': 'n_points'})
df_h = df_h[df_h['n_points'] >= POINTS_PER_HOUR / 2]

df_d = df_h.groupby('date', as_index=False).agg({'generation_kwh': 'sum',
                                                 'consumption_kwh': 'sum',
                                                 'hour': 'count'})
df_d = df_d[df_d['hour'] == 24]                                   # only the complete days
df_d['balance_kwh'] = df_d['generation_kwh'] - df_d['consumption_kwh']
df_d['deficit'] = df_d['balance_kwh'] < 0                         # more used than produced that day
df_d['season'] = df_d['date'].dt.month.map(SEASONS)
df_d['month'] = df_d['date'].astype('str').str[:7]                # '2025-01'
df_d['weekend'] = df_d['date'].dt.dayofweek >= 5                  # saturday = 5, sunday = 6
print("Complete days (24 hours measured) :", len(df_d))


## 4. Overview of the measurements
print("------- 2. Overview of the measurements -------")
print("Half of the measurements are at night, this is why the median production is close to 0.")
print(df[['generation_kw', 'consumption_kw', 'battery_soc_pct']].describe().round(2))


## 5. How much energy the shelter uses per day
cons = df_d['consumption_kwh']
low_days = (cons < 6).sum()                    # very small days : the shelter is probably closed
print("------- 3. Energy used per day -------")
print("On average the shelter uses", round(cons.mean(), 1), "kWh per day",
      "(half of the days below", round(cons.median(), 1), "kWh).")
print("The quietest day used", round(cons.min(), 1), "kWh and the busiest one", round(cons.max(), 1), "kWh.")
print(low_days, "days are below 6 kWh : the shelter was probably closed, only the base consumption was left.")

plt.figure(figsize=(8, 4))
df_d['consumption_kwh'].plot.hist(bins=30, color='darkorange')
plt.xlabel('energy used in one day (kWh)')
plt.ylabel('number of days')
plt.title('How much does the shelter use per day ?')
save_chart('02_consumption_per_day.png')


## 6. Seasons
by_season = df_d.groupby('season').agg({'consumption_kwh': 'mean', 'generation_kwh': 'mean',
                                        'deficit': 'mean', 'date': 'count'})
by_season = by_season.rename(columns={'consumption_kwh': 'consumption (kWh/day)',
                                      'generation_kwh': 'production (kWh/day)',
                                      'deficit': 'days in deficit (%)', 'date': 'number of days'})
by_season['days in deficit (%)'] = by_season['days in deficit (%)'] * 100
by_season = by_season.loc[SEASON_ORDER].round(1)                  # calendar order

busiest = by_season['consumption (kWh/day)'].idxmax()
quietest = by_season['consumption (kWh/day)'].idxmin()
print("------- 4. Seasons (means per day, some seasons appear twice in the data) -------")
print(by_season)
print("The shelter uses the most energy in", busiest, "and the least in", quietest + ".")
print("A day in deficit is a day where the shelter used more than the panels produced :",
      "the battery or the generator filled the gap.")

# each point is one day : above the dashed line, the shelter used more than the panels produced
plt.figure(figsize=(6.5, 6))
for season in SEASON_ORDER:
    one_season = df_d[df_d['season'] == season]
    plt.scatter(one_season['generation_kwh'], one_season['consumption_kwh'], s=12, label=season)
top = df_d[['generation_kwh', 'consumption_kwh']].max().max()
plt.plot([0, top], [0, top], color='grey', linestyle='--', label='production = consumption')
plt.xlabel('production (kWh per day)')
plt.ylabel('consumption (kWh per day)')
plt.title('Each day : production against consumption')
plt.legend()
save_chart('03_daily_balance.png')


## 7. Month by month
by_month = df_d.groupby('month').agg({'consumption_kwh': 'mean', 'generation_kwh': 'mean'})
lowest_month = by_month['consumption_kwh'].idxmin()
print("------- 5. Month by month -------")
print(by_month.round(1))
print("The lowest month is", lowest_month, "with", round(by_month.loc[lowest_month, 'consumption_kwh'], 1),
      "kWh per day. When the consumption falls the production falls too : the grid columns of the file",
      "are empty, so the shelter is most likely not connected to the grid and the panels stop when the",
      "battery is full. We measure the production that was used, not all the sun that was available.")

by_month.plot.bar(figsize=(11, 4), color=['darkorange', 'gold'])
plt.legend(['consumption', 'production'])
plt.xticks(rotation=45)
plt.xlabel('')
plt.ylabel('kWh per day (mean)')
plt.title('Consumption and production, month by month')
save_chart('04_month_by_month.png')


## 8. Weekdays and weekends
by_weekend = df_d.groupby(['season', 'weekend']).agg({'consumption_kwh': 'mean'}).round(1)
weekday_mean = df_d[df_d['weekend'] == False]['consumption_kwh'].mean()
weekend_mean = df_d[df_d['weekend'] == True]['consumption_kwh'].mean()
print("------- 6. Weekdays and weekends (weekend = True) -------")
print(by_weekend)
print("On average", round(weekday_mean, 1), "kWh on a weekday and", round(weekend_mean, 1), "kWh on a weekend day.")


## 9. The average day, hour by hour
profile = df.groupby(['season', 'hour'], as_index=False).agg({'generation_kw': 'mean', 'consumption_kw': 'mean'})

for number, column, title in [('05', 'generation_kw', 'production'), ('06', 'consumption_kw', 'consumption')]:
    plt.figure(figsize=(8, 4))
    for season in SEASON_ORDER:                                   # one line per season
        one_season = profile[profile['season'] == season]
        plt.plot(one_season['hour'], one_season[column], label=season)
    plt.xlabel('hour')
    plt.ylabel('kW')
    plt.title('Mean ' + title + ', hour by hour')
    plt.legend()
    save_chart(number + '_average_day_' + title + '.png')

print("------- 7. The average day (most useful result for the task planning) -------")
for season in SEASON_ORDER:
    one_season = profile[profile['season'] == season]
    good = one_season[one_season['generation_kw'] > one_season['consumption_kw']]['hour']
    print(season, ": the panels give more than the shelter uses from", good.min(), "h to", good.max() + 1, "h")
print("The consumption has peaks at meal times. The evening peak comes when there is no sun anymore,",
      "so it is taken from the battery : the tasks that can wait should be done in the sunny hours.")

# box plot : one box per hour with all the measurements of that hour
# half of them are inside the box, the circles are short peaks when big appliances start
df.boxplot(column='consumption_kw', by='hour', figsize=(11, 4))
plt.suptitle('')                                   # remove the title that pandas adds by itself
plt.title('Consumption by hour of the day (each circle is a peak)')
plt.xlabel('hour')
plt.ylabel('kW')
save_chart('07_consumption_by_hour.png')


## 10. Battery
soc_min = df.groupby('date', as_index=False).agg({'battery_soc_pct': 'min'})       # lowest level of each day
soc_min['season'] = soc_min['date'].dt.month.map(SEASONS)
battery = df.groupby('season').agg({'battery_soc_pct': 'mean'})
battery['lowest of the day (mean)'] = soc_min.groupby('season').agg({'battery_soc_pct': 'mean'})['battery_soc_pct']
battery = battery.rename(columns={'battery_soc_pct': 'mean level'}).loc[SEASON_ORDER].round(1)
low_time = (df['battery_soc_pct'] < 20).mean() * 100

soc_profile = df.groupby(['season', 'hour'], as_index=False).agg({'battery_soc_pct': 'mean'})
lowest_hour = soc_profile.groupby('hour').agg({'battery_soc_pct': 'mean'})['battery_soc_pct'].idxmin()
print("------- 8. Battery (levels in %) -------")
print(battery)
print("The battery is below 20 % during", round(low_time, 1), "% of the time.",
      "It is at its lowest around", lowest_hour, "h and full again in the afternoon.")

plt.figure(figsize=(8, 4))
for season in SEASON_ORDER:
    one_season = soc_profile[soc_profile['season'] == season]
    plt.plot(one_season['hour'], one_season['battery_soc_pct'], label=season)
plt.xlabel('hour')
plt.ylabel('battery level (%)')
plt.title('Battery level, hour by hour')
plt.legend()
save_chart('08_battery_level.png')


## 11. In short
production_mean = df_d['generation_kwh'].mean()
print("------- In short -------")
print("On average the panels produce", round(production_mean, 1), "kWh per day and the shelter uses",
      round(cons.mean(), 1), "kWh.")
if production_mean > cons.mean():
    print("So there is enough energy on average, but it comes in the middle of the day",
          "while the biggest needs are in the evening : this is why we plan the tasks in the sunny hours.")
else:
    print("So the panels do not cover all the needs on average, and the solar energy comes in the middle",
          "of the day while the biggest needs are in the evening : this is why we plan the tasks in the sunny hours.")

plt.show()   # show the 8 charts (close the windows to end the script)
