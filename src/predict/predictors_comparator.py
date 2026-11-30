"""Compare chronological CV and one-year training followed by later testing.

Run from the project folder: python -m src.predict.predictors_comparator
Reads local observations and cached weather without downloading anything.
"""

import argparse
import html
import json
from pathlib import Path

import sys

# Support running this file directly from the project or the editor.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

import config
import src.predict.data_preparation as preparation
import src.predict.predictor_models.linear_predictor as linear


def calculate_metrics(observed_power, predicted_power):
    """Compare any predictor: power-unit errors and dimensionless R²."""
    observed_power = np.asarray(observed_power, dtype=float)
    predicted_power = np.asarray(predicted_power, dtype=float)
    if (observed_power.ndim != 1 or observed_power.shape != predicted_power.shape
            or observed_power.size == 0):
        raise ValueError("Metrics need non-empty, equally sized 1D arrays.")
    if not np.isfinite(observed_power).all() or not np.isfinite(predicted_power).all():
        raise ValueError("Metrics cannot include missing or infinite values.")
    # A positive error means we predicted too much power for that hour.
    errors_power = predicted_power - observed_power
    squared_error = np.sum(errors_power ** 2)
    total_variation = np.sum((observed_power - observed_power.mean()) ** 2)
    # R² is undefined if every observed value is the same.
    r_squared = None if total_variation == 0 else float(1 - squared_error / total_variation)
    return {
        "mae": float(np.mean(np.abs(errors_power))),
        # RMSE gives bigger errors more weight because it squares them first.
        "rmse": float(np.sqrt(np.mean(errors_power ** 2))),
        "r_squared": r_squared,
        "mean_bias": float(np.mean(errors_power)),
        "observations": int(observed_power.size),
    }


def read_weather(csv_path):
    """Keep all weather columns, including the extra irradiance pvlib needs."""
    weather = pd.read_csv(csv_path)
    if "time" not in weather:
        raise ValueError("Weather CSV needs a time column with explicit UTC offsets.")
    for value in weather["time"]:
        stamp = pd.Timestamp(value)
        if pd.isna(stamp) or stamp.tzinfo is None:
            raise ValueError("Weather timestamps need explicit timezone offsets.")
    weather["time"] = pd.to_datetime(weather["time"], utc=True, format="ISO8601", errors="raise")
    return preparation.normalize_weather_columns(weather.set_index("time").sort_index())


def compare_predictors(hourly, weather, power_unit="native", timezone=config.TIMEZONE):
    """Return summary, hourly results and split details without changing inputs."""
    data = preparation.build_training_data(hourly, weather)
    train, test = preparation.split_chronologically(data, timezone=timezone)
    return evaluate_split(train, test, weather, power_unit, timezone)


def split_one_year(data, timezone=config.TIMEZONE, training_start=None):
    """Train over one local calendar year, then test all later eligible hours."""
    data = data.sort_index().copy()
    if (not isinstance(data.index, pd.DatetimeIndex) or data.index.tz is None
            or data.empty or data.index.hasnans or not data.index.is_unique):
        raise ValueError("Year evaluation needs non-empty, unique, timezone-aware timestamps.")
    first_date = (data.index.min() - pd.Timedelta(nanoseconds=1)).tz_convert(timezone).date()
    start = pd.Timestamp(first_date if training_start is None else training_start)
    if start.tzinfo is not None or start != start.normalize():
        raise ValueError("Use a local training start date, YYYY-MM-DD, without a time or timezone.")
    if start.date() < first_date:
        raise ValueError("Training start cannot precede the first eligible observation's local day.")
    start = start.tz_localize(timezone)
    end = start + pd.DateOffset(years=1)
    # Interval ends at midnight belong to the preceding day: train includes
    # the interval ending at the anniversary, test starts with the next hour.
    train = data[(data.index > start) & (data.index <= end)].copy()
    test = data[data.index > end].copy()
    if train.empty or test.empty:
        raise ValueError("Need one calendar year of history followed by later test observations.")
    return train, test, start, end


def compare_one_year(hourly, weather, power_unit="native", timezone=config.TIMEZONE,
                     training_start=None):
    """Fit each learned method once on a full seasonal cycle; do not refit on test."""
    data = preparation.build_training_data(hourly, weather)
    train, test, start, end = split_one_year(data, timezone, training_start)
    summary, predictions, details = evaluate_split(train, test, weather, power_unit, timezone)
    details["evaluation"] = "one calendar year of training, then all later eligible observations"
    details["training_window_start_local"] = start.isoformat()
    details["training_window_end_exclusive_local"] = end.isoformat()
    details["eligible_hours_before_training_start"] = len(data) - len(train) - len(test)
    details["seasonality_note"] = (
        "Training spans one calendar year with telemetry gaps; later test data may not span all four seasons. "
        "This experiment overlaps earlier evaluations and is not an independent unseen test."
    )
    return summary, predictions, details


def score_periods(predictions, weather, power_unit, timezone=config.TIMEZONE):
    """Expose month and season differences, including daylight-only errors."""
    if predictions.empty:
        raise ValueError("Period scores need non-empty predictions.")
    dates = (predictions.index - pd.Timedelta(nanoseconds=1)).tz_convert(timezone)
    seasons = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
               6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}
    groups = {
        "month": dates.strftime("%Y-%m"),
        "season": np.array([seasons[month] for month in dates.month]),
    }
    tables = []
    for grouping, labels in groups.items():
        for period in sorted(set(labels)):
            rows = predictions.loc[labels == period]
            status = "configured capacity; example equipment response; not calibrated to the shelter"
            if "pvlib" not in rows or rows["pvlib"].isna().any():
                status = "unavailable: no complete predictions for this period"
            scores = score_predictions(weather.loc[rows.index], rows, power_unit, status)
            scores.insert(0, "period", period)
            scores.insert(0, "grouping", grouping)
            scores["daylight_observations"] = int((weather.loc[rows.index, "shortwave_radiation"] > 0).sum())
            tables.append(scores)
    return pd.concat(tables, ignore_index=True)


def evaluate_split(train, test, weather, power_unit, timezone):
    """Refit every learned method on one shared training period and score later hours."""
    # Using the shared metrics alone does not require the tree-model libraries.
    from src.predict.predictor_models.random_forest_predictor import (
        fit_random_forest, predict_random_forest,
    )
    from src.predict.predictor_models.gradient_boosting_predictor import (
        fit_gradient_boosting, predict_gradient_boosting,
    )

    if power_unit not in ("native", "kW"):
        raise ValueError("Use native units or convert observations to kW first.")
    # Direct callers must obey the same rules as the shared preparation path.
    # Reject bad rows here rather than silently scoring a smaller test subset.
    prepared_train = preparation.build_training_data(train, train)
    prepared_test = preparation.build_training_data(test, test)
    if len(prepared_train) != len(train) or len(prepared_test) != len(test):
        raise ValueError("Training and testing need complete, finite, non-negative observations and weather.")
    train, test = prepared_train, prepared_test
    if train.index.max() >= test.index.min():
        raise ValueError("Training observations must all precede testing observations.")
    # Split once: each learned model sees identical earlier training hours.
    # Settings are fixed before testing; test scores do not tune the models.
    linear_model = linear.fit_linear(train, power_unit=power_unit)
    forest_model = fit_random_forest(
        train, power_unit=power_unit, random_state=config.RANDOM_STATE,
    )
    boosting_model = fit_gradient_boosting(
        train, power_unit=power_unit, random_state=config.RANDOM_STATE,
    )
    predictions = pd.DataFrame({
        "observed_power": test["generation_power"],
        "linear": linear.predict_linear(test, linear_model)["generation_power"],
        "random_forest": predict_random_forest(test, forest_model)["generation_power"],
        "gradient_boosting": predict_gradient_boosting(test, boosting_model)["generation_power"],
    }, index=test.index)
    for column in ["valid_samples", "coverage_fraction"]:
        if column in test:
            predictions[column] = test[column]

    # Never compare pvlib's kW against unknown native API values.
    pvlib_status = "configured capacity; example equipment response; not calibrated to the shelter"
    pvlib_columns = [
        "shortwave_radiation", "direct_normal_irradiance", "diffuse_radiation",
        "temperature_2m", "wind_speed_10m",
    ]
    missing_columns = sorted(set(pvlib_columns) - set(weather.columns))
    if power_unit == "native":
        pvlib_status = "unavailable: measured power unit is unconfirmed"
    elif missing_columns:
        pvlib_status = "unavailable: missing weather columns " + ", ".join(missing_columns)
    else:
        # Never drop hours just for pvlib: every score must use the same rows.
        pvlib_weather = weather.loc[test.index, pvlib_columns].apply(pd.to_numeric, errors="coerce")
        # pvlib accepts the same weather names and returns generation_power
        # like the learned models. Keep measured pressure when it is available.
        if "pressure" in weather:
            pvlib_weather["pressure"] = weather.loc[test.index, "pressure"]
        try:
            from src.predict.predictor_models.pvlib_predictor import predict_pvlib

            pvlib_predictions = predict_pvlib(pvlib_weather, interval_minutes=60)
            predictions["pvlib"] = pvlib_predictions["generation_power"].reindex(test.index)
            if not np.isfinite(predictions["pvlib"].to_numpy(dtype=float)).all():
                raise ValueError("pvlib did not return finite predictions for all test hours")
        except (ImportError, ValueError, KeyError) as error:
            predictions = predictions.drop(columns="pvlib", errors="ignore")
            pvlib_status = f"unavailable: {error}"

    summary = score_predictions(test, predictions, power_unit, pvlib_status)
    daylight = test["shortwave_radiation"] > 0
    details = {
        "power_unit": power_unit,
        "training_rows": len(train), "testing_rows": len(test),
        "training_start_utc": train.index.min().isoformat(),
        "training_end_utc": train.index.max().isoformat(),
        "testing_start_utc": test.index.min().isoformat(),
        "testing_end_utc": test.index.max().isoformat(),
        "daylight_testing_rows": int(daylight.sum()),
        "timezone_for_day_split": timezone,
        "evaluation_scope": "historical weather relationship; not validated day-ahead accuracy",
        "pvlib_equipment": "config.py capacity and AC limit; example panel response and assumed inverter efficiency",
        "extra_weather_needed_for_pvlib": missing_columns,
        "random_state": config.RANDOM_STATE,
    }
    return summary, predictions.rename_axis("time"), details


def score_predictions(test, predictions, power_unit, pvlib_status):
    """Use the same overall and daylight metrics for test and validation results."""
    if power_unit not in ("native", "kW"):
        raise ValueError("Use native units or convert observations to kW first.")
    if (predictions.empty or not isinstance(predictions.index, pd.DatetimeIndex)
            or predictions.index.tz is None or predictions.index.hasnans
            or not predictions.index.is_unique):
        raise ValueError("Scoring needs non-empty, unique, timezone-aware prediction timestamps.")
    if not test.index.is_unique or not predictions.index.isin(test.index).all():
        raise ValueError("Scoring weather must cover every prediction timestamp exactly once.")
    rows = []
    radiation = pd.to_numeric(test["shortwave_radiation"].reindex(predictions.index), errors="coerce")
    if not np.isfinite(radiation).all() or (radiation < 0).any():
        raise ValueError("Scoring needs finite, non-negative radiation for every prediction.")
    daylight = radiation > 0
    # Validate targets even if every method is unavailable.
    calculate_metrics(predictions["observed_power"], predictions["observed_power"])
    for name in ["linear", "random_forest", "gradient_boosting", "pvlib"]:
        row = {
            "model": name,
            "status": pvlib_status if name == "pvlib" else "evaluated",
            "power_unit": power_unit,
        }
        # Keep the schema stable for night-only periods and unavailable methods.
        for metric in ["mae", "rmse", "r_squared", "mean_bias", "observations",
                       "daylight_mae", "daylight_rmse"]:
            row[metric] = None
        if power_unit == "kW":
            row["predicted_energy_kwh"] = None
        # A model missing even one hour is not scored on a smaller, easier subset.
        values = pd.to_numeric(predictions[name], errors="coerce") if name in predictions else None
        if values is not None and np.isfinite(values).all():
            row.update(calculate_metrics(predictions["observed_power"], values))
            if daylight.any():
                daylight_metrics = calculate_metrics(
                    predictions.loc[daylight, "observed_power"], values.loc[daylight],
                )
                row["daylight_mae"] = daylight_metrics["mae"]
                row["daylight_rmse"] = daylight_metrics["rmse"]
            if power_unit == "kW":
                row["predicted_energy_kwh"] = float(values.sum())
        elif not row["status"].startswith("unavailable"):
            row["status"] = "unavailable: missing or non-finite predictions for one or more hours"
        rows.append(row)
    summary = pd.DataFrame(rows)
    for metric in ["mae", "rmse", "r_squared", "mean_bias", "daylight_mae", "daylight_rmse"]:
        summary[metric] = pd.to_numeric(summary[metric], errors="coerce")
    summary["observations"] = summary["observations"].astype("Int64")
    return summary


def make_validation_splits(data, n_splits=3, timezone=config.TIMEZONE,
                           minimum_train_days=7, minimum_validation_days=2):
    """Expand training into the past validation block; keep local days together.

    These are usable days, which can contain gaps or only a few valid hours.
    The caller must remove the final test period before creating these folds.
    """
    for value in [n_splits, minimum_train_days, minimum_validation_days]:
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError("Fold counts and minimum day counts must be positive integers.")
    data = data.sort_index().copy()
    if not isinstance(data.index, pd.DatetimeIndex) or data.index.tz is None:
        raise ValueError("Cross-validation needs timezone-aware timestamps.")
    if data.index.hasnans or not data.index.is_unique:
        raise ValueError("Cross-validation timestamps must be present and unique.")
    # Midnight ends the previous day's interval, including across DST changes.
    local_dates = (data.index - pd.Timedelta(nanoseconds=1)).tz_convert(timezone).date
    days = sorted(set(local_dates))
    required_days = minimum_train_days + n_splits * minimum_validation_days
    if len(days) < required_days:
        raise ValueError(
            f"Only {len(days)} development days before the final test. "
            f"Need at least {required_days} for {n_splits} folds "
            f"({minimum_train_days} initial training + {minimum_validation_days} per validation). "
            "Download more history or reduce --cv-splits."
        )
    # Split the later development days into disjoint validation blocks.
    validation_blocks = np.array_split(days[minimum_train_days:], n_splits)
    splits = []
    for block in validation_blocks:
        train = data[local_dates < block[0]].copy()
        validation = data[(local_dates >= block[0]) & (local_dates <= block[-1])].copy()
        splits.append((train, validation))
    return splits


def cross_validate_predictors(hourly, weather, power_unit="native",
                              timezone=config.TIMEZONE, n_splits=3) -> tuple:
    """Return final test results plus fold scores and pooled validation results."""
    data = preparation.build_training_data(hourly, weather)
    development, test = preparation.split_chronologically(data, timezone=timezone)
    splits = make_validation_splits(development, n_splits=n_splits, timezone=timezone)
    fold_scores, fold_predictions, fold_details = [], [], []
    for fold, (train, validation) in enumerate(splits, start=1):
        scores, predictions, details = evaluate_split(train, validation, weather, power_unit, timezone)
        scores.insert(0, "fold", fold)
        fold_scores.append(scores)
        fold_predictions.append(predictions)
        fold_details.append({
            "fold": fold,
            "training_rows": details["training_rows"],
            "validation_rows": details["testing_rows"],
            "training_start_utc": details["training_start_utc"],
            "training_end_utc": details["training_end_utc"],
            "validation_start_utc": details["testing_start_utc"],
            "validation_end_utc": details["testing_end_utc"],
            "daylight_validation_rows": details["daylight_testing_rows"],
        })
    cv_scores = pd.concat(fold_scores, ignore_index=True)
    # Each validation hour occurs once. Pool errors over hours, rather than
    # giving a sparse fold the same weight as one with many observations.
    pooled = pd.concat(fold_predictions).sort_index()
    pvlib_status = "configured capacity; example equipment response; not calibrated to the shelter"
    if "pvlib" not in pooled or pooled["pvlib"].isna().any():
        statuses = cv_scores.loc[cv_scores["model"] == "pvlib", "status"].unique()
        pvlib_status = "unavailable in one or more folds: " + "; ".join(statuses)
    cv_summary = score_predictions(development.loc[pooled.index], pooled, power_unit, pvlib_status)
    for metric in ["mae", "rmse", "r_squared", "mean_bias", "daylight_mae", "daylight_rmse"]:
        if metric in cv_scores:
            grouped = cv_scores.groupby("model")[metric]
            cv_summary[metric + "_fold_mean"] = cv_summary["model"].map(grouped.mean())
            cv_summary[metric + "_fold_std"] = cv_summary["model"].map(grouped.std(ddof=0))
    counts = cv_scores.groupby("model")["observations"].count()
    cv_summary["folds_evaluated"] = cv_summary["model"].map(counts)
    cv_predictions = pd.concat(fold_predictions, keys=range(1, n_splits + 1), names=["fold", "time"])
    # Final fitting uses all development observations, never the final targets.
    summary, predictions, details = evaluate_split(development, test, weather, power_unit, timezone)
    details["cross_validation"] = {
        "method": "expanding window on whole usable local days",
        "n_splits": n_splits,
        "minimum_initial_training_days": 7,
        "minimum_validation_days_per_fold": 2,
        "validation_rows": len(pooled),
        "folds": fold_details,
        "summary_metrics": "pooled validation hours; fold means and population standard deviations also reported",
        "model_settings": "fixed; no hyperparameter search",
        "test_isolation": "last 20% of usable days (at least two) excluded from every fold",
        "prior_test_use": "some historical observations were already scored in earlier comparisons; use new data for an untouched final assessment",
    }
    return summary, predictions, details, cv_summary, cv_scores, cv_predictions


def save_tables(summary, predictions, details, output_dir,
                cv_summary=None, cv_scores=None, cv_predictions=None):
    """Save CSVs and a standalone HTML table without extra libraries."""
    if cv_summary is None and (cv_scores is not None or cv_predictions is not None):
        raise ValueError("Provide all three cross-validation tables together.")
    if cv_summary is not None and (cv_scores is None or cv_predictions is None):
        raise ValueError("Provide all three cross-validation tables together.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / "predictors_comparison.csv", index=False)
    predictions.to_csv(output_dir / "predictors_hourly.csv")
    cv_document = ""
    if cv_summary is not None and cv_scores is not None and cv_predictions is not None:
        cv_summary.to_csv(output_dir / "predictors_cv_summary.csv", index=False)
        cv_scores.to_csv(output_dir / "predictors_cv_folds.csv", index=False)
        cv_predictions.to_csv(output_dir / "predictors_cv_hourly.csv")
        periods = pd.DataFrame(details["cross_validation"]["folds"])
        cv_document = f"""<h2>Cross-validation results</h2>
<p>Training expands before each later validation block. Final test hours are excluded.
Overall metrics pool all validation hours; fold means and standard deviations show variation.
Days with data gaps remain incomplete. pvlib uses fixed equipment settings and needs no fitting.
Some historical observations were already scored in earlier comparisons; new observations
are needed for a previously unseen assessment after model selection.</p>
<h3>Validation summary</h3><div class="table">
{cv_summary.to_html(index=False, border=0, na_rep="—", float_format=lambda value: f"{value:.3f}")}
</div><h3>Fold periods</h3><div class="table">{periods.to_html(index=False, border=0)}</div>
<h3>Results by fold</h3><div class="table">
{cv_scores.to_html(index=False, border=0, na_rep="—", float_format=lambda value: f"{value:.3f}")}
</div>"""
    (output_dir / "comparison_details.json").write_text(
        json.dumps(details, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    notes = (
        f"{details['training_rows']} training hours; {details['testing_rows']} test hours "
        f"({details['daylight_testing_rows']} with sunlight). "
        f"Test: {details['testing_start_utc']} to {details['testing_end_utc']}. "
        f"Power unit: {details['power_unit']}. "
        "Lower MAE/RMSE is better; higher R² is better. "
        "Mean bias is prediction minus observation. Blank cells mean unavailable. "
        "Hourly timestamps are UTC interval ends; missing hours are excluded. "
        "Native units cannot be converted to kWh without confirmation. "
        f"Weather: {details.get('weather_source', 'unspecified')}. "
        f"Evaluation: {details['evaluation_scope']}. "
        f"pvlib: {details['pvlib_equipment']}."
    )
    if "data_quality" in details:
        quality = details["data_quality"]
        notes += (
            f" Hourly coverage: at least {quality['minimum_valid_samples_per_hour']} of "
            f"{quality['expected_samples_per_hour']} readings. "
            "Observed hourly power is the mean of available valid readings; missing samples are not filled."
        )
    if "training_window_start_local" in details:
        notes += (
            f" Training window: {details['training_window_start_local']} to "
            f"{details['training_window_end_exclusive_local']} (exclusive). "
            + details["seasonality_note"]
        )
    document = f"""<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Solar predictor comparison</title>
<style>
body {{font: 16px system-ui, sans-serif; margin: 2rem; color: #183136; background: #f5f8f8}}
h1, h2 {{color: #185b55}} p {{max-width: 1000px; line-height: 1.6}}
.table {{overflow-x: auto; background: white; margin-bottom: 2rem}}
table {{border-collapse: collapse; width: 100%; font-size: 14px}}
th, td {{padding: 12px; border-bottom: 1px solid #dce5e5; text-align: right}}
th {{background: #e2efec}} td:first-child, th:first-child {{text-align: left}}
tr:hover {{background: #f0f7f5}}
</style><h1>Solar predictor comparison</h1><p>{html.escape(notes)}</p>
{cv_document}
<h2>Final test results</h2><div class="table">
{summary.to_html(index=False, border=0, na_rep="—", float_format=lambda value: f"{value:.3f}")}
</div><h2>Hourly results</h2><p>All power columns use {html.escape(details['power_unit'])}.
Where included, valid_samples is the reading count and coverage_fraction is the fraction of expected readings.</p>
<div class="table">
{predictions.to_html(border=0, na_rep="—", float_format=lambda value: f"{value:.3f}")}
</div></html>"""
    (output_dir / "predictors_comparison.html").write_text(document, encoding="utf-8")


def main():
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--energy-csv", type=Path, default=project_root / config.RAW_DATA_PATH)
    parser.add_argument("--weather-csv", type=Path,
                        default=project_root / config.WEATHER_DATA_PATH)
    parser.add_argument("--power-unit", choices=["native", "W", "kW"], default=config.SOURCE_POWER_UNIT)
    parser.add_argument("--sample-minutes", type=int, default=config.SOURCE_INTERVAL_MINUTES)
    parser.add_argument("--output-dir", type=Path, default=project_root / "data/private/comparison")
    parser.add_argument("--cv-splits", type=int, default=3,
                        help="Number of expanding-window validation folds before the final test (default: 3).")
    parser.add_argument("--evaluation", choices=["cross-validation", "year", "both"], default="both")
    parser.add_argument("--training-start", help="Local YYYY-MM-DD start for the one-year window; default: first eligible day.")
    parser.add_argument("--skip-graphs", action="store_true")
    arguments = parser.parse_args()
    try:
        plant_data = pd.read_csv(arguments.energy_csv, dtype={"station_id": str})
        hourly, quality = preparation.prepare_generation(
            plant_data, arguments.power_unit, sample_minutes=arguments.sample_minutes,
        )
        weather = read_weather(arguments.weather_csv)
        weather_source = "local CSV; forecast issue times have not been verified"
        sidecar = arguments.weather_csv.with_suffix(".metadata.json")
        if sidecar.exists():
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            for key, value in [("latitude", config.LATITUDE), ("longitude", config.LONGITUDE)]:
                if key in metadata and metadata[key] != value:
                    raise ValueError("Weather cache coordinates differ from config.py.")
            weather_source = metadata.get("source", weather_source)
        power_unit = quality["output_power_unit"]
        data = preparation.build_training_data(hourly, weather)
        results = {}
        if arguments.evaluation in ["cross-validation", "both"]:
            summary, predictions, details, cv_summary, cv_scores, cv_predictions = cross_validate_predictors(
                hourly, weather, power_unit=power_unit, n_splits=arguments.cv_splits,
            )
            results["Cross-validation"] = {
                "summary": cv_summary, "details": details,
                "predictions": cv_predictions.droplevel("fold").sort_index(),
                "fold_scores": cv_scores, "fold_predictions": cv_predictions,
            }
            results["20% chronological test"] = {"summary": summary, "predictions": predictions, "details": details}
        if arguments.evaluation in ["year", "both"]:
            year_summary, year_predictions, year_details = compare_one_year(
                hourly, weather, power_unit=power_unit, training_start=arguments.training_start,
            )
            start = pd.Timestamp(year_details["training_window_start_local"])
            results["One-year training"] = {
                "summary": year_summary, "predictions": year_predictions, "details": year_details,
                "eligible_data": data.loc[data.index > start],
            }
        for result in results.values():
            result["details"].update({
                "data_quality": quality, "weather_source": weather_source,
                "hours_without_weather": quality["accepted_hours"] - len(data),
                "hours_without_weather_percent": 100 * (quality["accepted_hours"] - len(data)) / quality["accepted_hours"],
            })
            result["period_scores"] = score_periods(result["predictions"], weather, power_unit)
        arguments.output_dir.mkdir(parents=True, exist_ok=True)
        hourly.to_csv(arguments.output_dir / "hourly_coverage.csv")
        if "Cross-validation" in results:
            validation = results["Cross-validation"]
            final_test = results["20% chronological test"]
            save_tables(final_test["summary"], final_test["predictions"], final_test["details"],
                        arguments.output_dir, cv_summary=validation["summary"],
                        cv_scores=validation["fold_scores"], cv_predictions=validation["fold_predictions"])
            results["Cross-validation"]["period_scores"].to_csv(arguments.output_dir / "predictors_cv_periods.csv", index=False)
            results["20% chronological test"]["period_scores"].to_csv(arguments.output_dir / "predictors_periods.csv", index=False)
        if "One-year training" in results:
            year_result = results["One-year training"]
            year_dir = arguments.output_dir / "year"
            save_tables(year_result["summary"], year_result["predictions"], year_result["details"], year_dir)
            results["One-year training"]["period_scores"].to_csv(year_dir / "predictors_periods.csv", index=False)
            results["One-year training"]["eligible_data"].to_csv(year_dir / "eligible_hours.csv", index_label="time")
        from src.predict.evaluation_report import save_terminal_report, save_static_overview
        from src.predict.plot_evaluation import save_python_graphs

        save_terminal_report(results, quality, arguments.output_dir)
        if not arguments.skip_graphs:
            for graph_path in save_python_graphs(results, hourly, arguments.output_dir / "plots"):
                print(f"Graph: {graph_path}")
            print(f"Overview: {save_static_overview(results, hourly, arguments.output_dir)}")
        # Reusing a folder for just one experiment must not load old results
        # from a different experiment during later graph regeneration.
        (arguments.output_dir / "evaluation_run.json").write_text(
            json.dumps({"evaluation": arguments.evaluation}, indent=2) + "\n", encoding="utf-8",
        )
    except (ValueError, OSError, ImportError) as error:
        parser.exit(1, f"Comparison stopped: {error}\n")
    print(f"Saved evaluation outputs to {arguments.output_dir}")


if __name__ == "__main__":
    main()
