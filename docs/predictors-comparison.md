# Compare solar predictors

Run from the project folder:

```powershell
python -m src.predict.predictors_comparator
```

The default runs **both** chronological cross-validation and a separate
one-calendar-year training experiment. It prints a terminal report and saves
the same text as `evaluation_report.txt`, plus six Matplotlib graphs in `plots/`
and a combined overview PNG. Use `--skip-graphs` for tables and terminal text only.
`--evaluation cross-validation` or `--evaluation year` runs just one experiment.

To regenerate the Python graphs from saved results and display them in
Matplotlib windows with zoom/pan controls, run:

```powershell
python -m src.predict.plot_evaluation --show
```

Omit `--show` to save PNG files without opening windows. The plotting script
does not fit models or download data. Use `--input-dir` for another saved
comparison folder or `--output-dir` to choose where PNGs go. The main comparison
command also generates these Python graphs automatically.

The command reads `data/private/energy.csv` and the existing weather cache at
`data/private/weather.csv`. It does not download data. Override
these with `--energy-csv` and `--weather-csv` if needed.

Hourly observations accept at least **10 of 12** valid five-minute readings.
Each target is the mean of those available readings; missing values are not
filled. Hours with fewer than 10 valid readings are excluded for every method.
The threshold and complete/partial/accepted hour counts are recorded in the
data-quality metadata. Hourly prediction CSVs retain `valid_samples` and
`coverage_fraction` so partial observations remain identifiable. A partial-hour
mean is an estimate of the full-hour mean and may be biased by systematic gaps.

It compares linear regression, random forest, gradient boosting and pvlib using
**chronological cross-validation followed by a separate final test**:

1. Reserve the last 20% of usable local days (at least two) for the final test.
2. Start with seven earlier usable days for training. Divide the remaining
   development days into three consecutive validation blocks, each with at
   least two usable days.
3. Fit the learned models again for each block, using only observations before
   that block. Training expands to include earlier validation observations.
4. Fit on all development observations and evaluate the separate final test.

Every available method uses identical training and evaluation hours. pvlib uses
fixed equipment settings rather than learning from training observations, but
is evaluated on the same validation and final test hours. Randomly shuffled
folds would let future observations influence predictions of the past, so they
are not used here. Each local day stays together, including at daylight saving
transitions; an interval ending at midnight belongs to the preceding day.

Use `--cv-splits 5` to request five validation folds. The default three folds
need at least 13 usable development days (7 + 3 × 2), in addition to the final
test days. Insufficient history stops with an explanation; reduce the fold
count or collect more data. A usable day can contain just a few measured hours,
and gaps between usable days remain gaps. Actual usable coverage determines
the split instead of the proposed dates in `config.py`. Model settings
are fixed; this command does not tune hyperparameters or select a winning model.

## Full-year training and seasonality

The separate year experiment starts on the first eligible local day and trains
on all eligible hours within the following calendar year. For the current data,
the window is 21 January 2025 through 20 January 2026. Testing uses all eligible
later observations, with no refitting on those test targets. It is one fit per
learned method over a yearly seasonal cycle, rather than repeated training epochs.
Use `--training-start 2025-02-01` to choose another local start date, provided
there is a calendar year of history and later testing data. Calendar-year offsets
handle leap years; interval-ending midnight remains in the preceding day's data.

Seasonality is why a January-only training fold cannot establish performance
in summer. The existing CV folds measure performance with expanding history;
early folds do not contain every season. Full-year training exposes the models
to all four seasons, subject to telemetry gaps. It does not establish accuracy
in a season missing from the later test. The current later test covers January
through early April, with only a few April observations.

Year outputs go to `year/`: `predictors_comparison.csv`, `predictors_hourly.csv`,
`predictors_comparison.html`, `comparison_details.json`, `eligible_hours.csv`
(the exact joined training/test inputs for reproducible coverage plots), and
`predictors_periods.csv`.
The last file groups scores by local calendar month and by meteorological season
(winter Dec–Feb, spring Mar–May, summer Jun–Aug, autumn Sep–Nov). It reports the
number of observations and daylight observations, overall errors and daylight
errors. These observational counts matter when comparing months of unequal
coverage. The learned features remain radiation, temperature and wind; snow,
sun angle and calendar season are not separate learned features yet.

The year experiment and CV experiment reuse some observations. They are separate
experiments, not independent confirmations, and their scores reflect different
training sizes and testing periods. A full year of time span does not imply a
full year of complete telemetry.

## Data excluded from evaluation

The terminal report and metadata distinguish two denominators:

- `excluded_hours_percent`: rejected hourly intervals divided by **all candidate
  hours between the first and last source timestamp**, including empty hours.
- `raw_rows_not_used_percent`: downloaded records that do not contribute to
  accepted hourly averages divided by **all downloaded records**. This includes
  invalid readings and valid readings in hours below the coverage threshold.
  Undownloaded readings cannot be counted as downloaded records.

Weather matching losses are reported separately as a percentage of accepted
hours. Training observations are used by fitting, even when they are not scored
as validation/test observations; they are not counted as discarded data.

Outputs default to ignored `data/private/comparison/`:

- `predictors_comparison.html`: validation summary, fold periods, scores by fold
  and final test tables.
- `predictors_cv_summary.csv`: pooled validation metrics and mean/standard
  deviation of each fold's metrics, with the number of evaluated folds.
- `predictors_cv_folds.csv`: one row per method per validation fold.
- `predictors_cv_hourly.csv`: validation observations and predictions, with
  `fold` and UTC `time` identifying each row.
- `predictors_comparison.csv`: final test scores, one row per method, including
  unavailable methods.
- `predictors_hourly.csv`: final test observations and predictions.
- `comparison_details.json`: final test and fold periods, counts, units, weather
  source and data quality.
- `hourly_coverage.csv`: all candidate hours, reading counts and acceptance flags.
- `predictors_cv_periods.csv`: validation metrics grouped by month and season.
- `evaluation_report.txt`: saved copy of the terminal report.
- `plots/`: six PNGs generated by `src/predict/plot_evaluation.py`: data coverage,
  chronological split timeline, model errors, monthly daylight errors, test
  predictions, and monthly seasonal coverage for the year experiment.
- `predictors_overview.png`: an exportable four-panel overview of coverage,
  later-test errors and monthly daylight errors, created with Matplotlib.

The summary reports MAE, RMSE, R², mean bias, number of test observations and
daylight MAE/RMSE. Lower errors and higher R² are better; positive bias means
overprediction. Every available model is scored against identical observations.
Missing measurements are excluded, rather than filled with zero. Daylight scores
help expose errors that an abundance of night-time zeros can hide.

Pooled validation metrics calculate errors over all validation hours together.
They account for unequal hourly coverage between folds. The `*_fold_mean` and
`*_fold_std` columns describe variability between folds (population standard
deviation, `ddof=0`); fold means give each available fold equal weight. R² stays
blank when the observed power is constant. A method missing any validation
hours receives no pooled score; available fold scores remain visible.

The source power unit follows `config.SOURCE_POWER_UNIT` (currently `W`).
The weather file follows `config.WEATHER_DATA_PATH` (currently `data/private/weather.csv`).
Confirmed W inputs are converted to kW before fitting. Use `--power-unit` to
override the configured source unit for another export. Energy totals cover
only evaluated intervals, not missing hours.

pvlib appears as unavailable while the measured unit is unknown or the weather
lacks direct normal/diffuse irradiance. It needs all five weather columns used
by `predict_pvlib` for the same test hours. All predictors accept the Open-Meteo
weather names and return `generation_power` on UTC interval-ending timestamps.
pvlib also accepts the older `ghi`, `dni`, `dhi`, `temp_air` and `wind_speed`
names. Its power is always in kW; it needs equipment settings rather than a
trained model. Its output keeps `generation_kw`, `generation_kwh` and
`inverter_standby_kwh`, with signed `raw_generation_power` before clipping and
the same zero-generation rule at zero radiation as the learned models.
Optional `pressure` is in Pa and is passed through by the comparator.

pvlib now uses the total array capacity and per-inverter AC limit in config.py.
The panel response and inverter efficiency remain assumptions; scores identify
this example equipment response until calibrated. See [the pvlib guide](pvlib-predictor.md)
for the capacity model and conversion to the scheduling input format.

These results test a historical weather relationship. Reanalysis weather and
these observations do not establish operational day-ahead accuracy or
seasonal performance. The final test targets never enter the CV folds or model
fitting. However, some historical observations were already scored in earlier
comparisons: changing coverage rules does not make them previously unseen again. Use CV
to guide method choices and retain newly collected observations for an untouched
final assessment. Repeatedly choosing methods based on the final test scores
would also turn that test into selection data.
