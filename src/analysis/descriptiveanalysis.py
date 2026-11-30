# descriptiveanalysis.py
# Descriptive statistics of the clean energy data of the Refugi de l'Illa.
# It prints the main results and writes a report that is easy to read :
#   outputs/descriptive/descriptive_analysis.html   text + tables + charts
#   outputs/descriptive/*.png                       the charts alone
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
    """save the current chart as a png and return the html line that shows it in the report"""
    plt.savefig(os.path.join(FIGURES_DIR, file_name), dpi=120, bbox_inches='tight')
    plt.close()
    return '<img src="' + file_name + '">'


## 1. Read the clean data and add the columns we need
df = pd.read_table(config.CLEAN_DATA_PATH, delimiter=',')
df['time'] = pd.to_datetime(df['time'], utc=True).dt.tz_convert(config.TIMEZONE)
df['date'] = pd.to_datetime(df['time'].dt.date)            # the day
df['hour'] = df['time'].dt.hour                            # 0 to 23
df['season'] = df['time'].dt.month.map(SEASONS)

report = '<h1>' + config.SHELTER_NAME + ' : what the energy data tells us</h1>'


## 2. Period and quality of the data
first_day = df['date'].min().strftime('%d/%m/%Y')
last_day = df['date'].max().strftime('%d/%m/%Y')
print("Data from", first_day, "to", last_day, ":", len(df), "measurements")

coverage = df.groupby('date', as_index=False).agg({'time': 'count'})
coverage['coverage_pct'] = coverage['time'] / (24 * POINTS_PER_HOUR) * 100

plt.figure(figsize=(11, 3.5))
plt.bar(coverage['date'], coverage['coverage_pct'], width=1, color='steelblue')
plt.ylabel('measurements present (%)')
plt.title('Data coverage, day by day (no bar = no data that day)')
report += '<h2>1. The data</h2>'
report += ('<p>The monitoring website of the shelter gives one measurement every '
           + str(config.SOURCE_INTERVAL_MINUTES) + ' minutes. After cleaning we have <b>' + str(len(df))
           + ' measurements</b>, from ' + first_day + ' to ' + last_day + '. Each bar below is one day : '
           'a full bar means that no measurement is missing that day.</p>')
report += save_chart('01_data_coverage.png')


## 3. From power to energy
# The mean power during one hour (kW) is the energy of that hour (kWh).
# We keep the hours with at least half of their measurements, and the days with their 24 hours.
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
print("Complete days :", len(df_d))

report += ('<p>The website gives a power (kW) at one instant. To talk about energy (kWh) we take the mean '
           'power of each hour : 1 kW during one hour is 1 kWh. The energy of a day is the sum of its 24 hours. '
           'We only keep the days where the 24 hours are measured : <b>' + str(len(df_d)) + ' days</b>.</p>')


## 4. Overview of the measurements
overview = df[['generation_kw', 'consumption_kw', 'battery_soc_pct']].describe().round(2)
print("------- overview -------")
print(overview)
report += '<h2>2. Overview of the measurements</h2>'
report += ('<p>Half of the measurements are at night, this is why the median production is close to 0. '
           'The battery level is in %.</p>')
report += overview.to_html()


## 5. Consumption per day
cons = df_d['consumption_kwh']
low_days = (cons < 6).sum()                    # very small days : the shelter is probably closed
print("Consumption per day : mean", round(cons.mean(), 1), "kWh, min", round(cons.min(), 1),
      "kWh, max", round(cons.max(), 1), "kWh")

df_d['consumption_kwh'].plot.hist(bins=30, figsize=(8, 4), color='darkorange')
plt.xlabel('energy used in one day (kWh)')
plt.ylabel('number of days')
plt.title('How much does the shelter use per day ?')
report += '<h2>3. How much energy the shelter uses</h2>'
report += ('<p>On average the shelter uses <b>' + str(round(cons.mean(), 1)) + ' kWh per day</b> '
           '(half of the days below ' + str(round(cons.median(), 1)) + ' kWh). The quietest day used '
           + str(round(cons.min(), 1)) + ' kWh and the busiest one ' + str(round(cons.max(), 1)) + ' kWh. '
           + str(low_days) + ' days are below 6 kWh : the shelter was probably closed, '
           'only the base consumption was left.</p>')
report += save_chart('02_consumption_per_day.png')


## 6. Seasons
by_season = df_d.groupby('season').agg({'consumption_kwh': 'mean', 'generation_kwh': 'mean',
                                        'deficit': 'mean', 'date': 'count'})
by_season = by_season.rename(columns={'consumption_kwh': 'consumption (kWh/day)',
                                      'generation_kwh': 'production (kWh/day)',
                                      'deficit': 'days in deficit (%)', 'date': 'number of days'})
by_season['days in deficit (%)'] = by_season['days in deficit (%)'] * 100
by_season = by_season.loc[SEASON_ORDER].round(1)                  # calendar order
print("------- by season -------")
print(by_season)

busiest = by_season['consumption (kWh/day)'].idxmax()
quietest = by_season['consumption (kWh/day)'].idxmin()
report += '<h2>4. Seasons</h2>'
report += ('<p>We compare means per day, because some seasons appear twice in the data and others only once. '
           'The shelter uses the most energy in <b>' + busiest + '</b> ('
           + str(by_season.loc[busiest, 'consumption (kWh/day)']) + ' kWh per day) and the least in <b>'
           + quietest + '</b> (' + str(by_season.loc[quietest, 'consumption (kWh/day)']) + ' kWh per day). '
           'A day "in deficit" is a day where the shelter used more than the panels produced : '
           'the battery or the generator filled the gap.</p>')
report += by_season.to_html()


## 7. Month by month
by_month = df_d.groupby('month').agg({'consumption_kwh': 'mean', 'generation_kwh': 'mean'})
lowest_month = by_month['consumption_kwh'].idxmin()

by_month.plot.bar(figsize=(11, 4), color=['darkorange', 'gold'])
plt.legend(['consumption', 'production'])
plt.xticks(rotation=45)
plt.xlabel('')
plt.ylabel('kWh per day (mean)')
plt.title('Consumption and production, month by month')
report += '<h2>5. Month by month</h2>'
report += ('<p>The lowest month is <b>' + lowest_month + '</b> with '
           + str(round(by_month.loc[lowest_month, 'consumption_kwh'], 1)) + ' kWh per day. '
           'When the consumption falls, the production falls too. The grid columns of the file are empty, '
           'so the shelter is most likely not connected to the grid : when the battery is full and nobody '
           'uses electricity, the panels stop. The production we measure is the production that was used, '
           'not all the sun that was available.</p>')
report += save_chart('03_month_by_month.png')


## 8. Weekdays and weekends
by_weekend = df_d.groupby(['season', 'weekend']).agg({'consumption_kwh': 'mean'}).round(1)
by_weekend = by_weekend.rename(columns={'consumption_kwh': 'consumption (kWh/day)'})
weekday_mean = df_d[df_d['weekend'] == False]['consumption_kwh'].mean()
weekend_mean = df_d[df_d['weekend'] == True]['consumption_kwh'].mean()
print("Weekday :", round(weekday_mean, 1), "kWh / weekend :", round(weekend_mean, 1), "kWh")
report += '<h2>6. Weekdays and weekends</h2>'
report += ('<p>On average the shelter uses ' + str(round(weekday_mean, 1)) + ' kWh on a weekday and '
           + str(round(weekend_mean, 1)) + ' kWh on a weekend day (weekend = True in the table).</p>')
report += by_weekend.to_html()


## 9. The average day, hour by hour
profile = df.groupby(['season', 'hour'], as_index=False).agg({'generation_kw': 'mean', 'consumption_kw': 'mean'})

charts_day = ''
for number, column, title in [('04', 'generation_kw', 'production'), ('05', 'consumption_kw', 'consumption')]:
    plt.figure(figsize=(8, 4))
    for season in SEASON_ORDER:                                   # one line per season
        one_season = profile[profile['season'] == season]
        plt.plot(one_season['hour'], one_season[column], label=season)
    plt.xlabel('hour')
    plt.ylabel('kW')
    plt.title('Mean ' + title + ', hour by hour')
    plt.legend()
    charts_day += save_chart(number + '_average_day_' + title + '.png')

sun_hours = ''
for season in SEASON_ORDER:
    one_season = profile[profile['season'] == season]
    good = one_season[one_season['generation_kw'] > one_season['consumption_kw']]['hour']
    print(season, ": the sun gives more than the shelter uses from", good.min(), "h to", good.max() + 1, "h")
    sun_hours += '<li>' + season + ' : from ' + str(good.min()) + 'h to ' + str(good.max() + 1) + 'h</li>'

report += '<h2>7. The average day</h2>'
report += ('<p>This is the most useful result for the task planning. The panels give more energy than the '
           'shelter uses during these hours :</p><ul>' + sun_hours + '</ul>'
           '<p>The consumption has peaks at meal times (morning, midday and around 20h). The evening peak '
           'comes when there is no sun anymore, so it is taken from the battery. The tasks that can wait '
           '(washing machine, dishwasher, water pump...) should be done in the sunny hours.</p>')
report += charts_day


## 10. Battery
soc_min = df.groupby('date', as_index=False).agg({'battery_soc_pct': 'min'})       # lowest level of each day
soc_min['season'] = soc_min['date'].dt.month.map(SEASONS)
battery = df.groupby('season').agg({'battery_soc_pct': 'mean'})
battery['lowest of the day (mean)'] = soc_min.groupby('season').agg({'battery_soc_pct': 'mean'})['battery_soc_pct']
battery = battery.rename(columns={'battery_soc_pct': 'mean level'}).loc[SEASON_ORDER].round(1)
low_time = (df['battery_soc_pct'] < 20).mean() * 100

soc_profile = df.groupby(['season', 'hour'], as_index=False).agg({'battery_soc_pct': 'mean'})
plt.figure(figsize=(8, 4))
for season in SEASON_ORDER:
    one_season = soc_profile[soc_profile['season'] == season]
    plt.plot(one_season['hour'], one_season['battery_soc_pct'], label=season)
plt.xlabel('hour')
plt.ylabel('battery level (%)')
plt.title('Battery level, hour by hour')
plt.legend()
lowest_hour = soc_profile.groupby('hour').agg({'battery_soc_pct': 'mean'})['battery_soc_pct'].idxmin()
print("Battery below 20 % :", round(low_time, 1), "% of the time, lowest at", lowest_hour, "h")

report += '<h2>8. Battery</h2>'
report += ('<p>The battery is below 20 % during <b>' + str(round(low_time, 1)) + ' % of the time</b>. '
           'It is at its lowest around ' + str(lowest_hour) + 'h, after the night, and it is full again '
           'in the afternoon. Levels in % :</p>')
report += battery.to_html() + save_chart('06_battery_level.png')


## 11. What we keep in mind
production_mean = df_d['generation_kwh'].mean()
if production_mean > cons.mean():
    in_short = 'So there is enough energy on average, but'
else:
    in_short = 'So the panels do not cover all the needs on average, and'
report += '<h2>9. In short</h2>'
report += ('<p>On average the panels produce ' + str(round(production_mean, 1)) + ' kWh per day '
           'and the shelter uses ' + str(round(cons.mean(), 1)) + ' kWh. ' + in_short + ' the solar energy '
           'comes in the middle of the day while the biggest needs are in the evening. '
           'This is why the project plans the tasks in the sunny hours.</p>')


## 12. Write the report
page = ('<html><head><meta charset="utf-8"><title>Descriptive analysis</title><style>'
        'body { font-family: Arial; max-width: 950px; margin: 30px auto; color: #222; line-height: 1.5 }'
        'img { max-width: 100%; margin: 10px 0 }'
        'table { border-collapse: collapse; margin: 10px 0 } td, th { border: 1px solid #ccc; padding: 5px 10px }'
        '</style></head><body>' + report + '</body></html>')

report_path = os.path.join(FIGURES_DIR, 'descriptive_analysis.html')
with open(report_path, 'w', encoding='utf-8') as f:
    f.write(page)
print("Report saved :", report_path)
