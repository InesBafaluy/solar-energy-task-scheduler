"""Plot saved evaluation results with Matplotlib; use --show for Python windows.

Run from the project folder: python -m src.predict.plot_evaluation --show
This reads saved CSVs and does not retrain models or download data.
"""

import argparse
import json
from pathlib import Path

import sys

# Support running this file directly from the project or the editor.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd


def read_hourly(path):
    data = pd.read_csv(path)
    data["time"] = pd.to_datetime(data["time"], utc=True)
    return data.set_index("time").sort_index()


def load_results(input_dir):
    """Read the same tables saved by predictors_comparator.py."""
    input_dir = Path(input_dir)
    results = {}
    run_path = input_dir / "evaluation_run.json"
    evaluation = "both"
    if run_path.exists():
        evaluation = json.loads(run_path.read_text(encoding="utf-8"))["evaluation"]
        if evaluation not in ["cross-validation", "year", "both"]:
            raise ValueError("Unknown evaluation in evaluation_run.json.")
    if evaluation in ["cross-validation", "both"] and (input_dir / "predictors_cv_summary.csv").exists():
        details = json.loads((input_dir / "comparison_details.json").read_text(encoding="utf-8"))
        cv_predictions = read_hourly(input_dir / "predictors_cv_hourly.csv").drop(columns="fold")
        results["Cross-validation"] = {
            "details": details,
            "summary": pd.read_csv(input_dir / "predictors_cv_summary.csv"),
            "predictions": cv_predictions,
        }
        results["20% chronological test"] = {
            "details": details,
            "summary": pd.read_csv(input_dir / "predictors_comparison.csv"),
            "predictions": read_hourly(input_dir / "predictors_hourly.csv"),
        }
        for label, filename in [("Cross-validation", "predictors_cv_periods.csv"),
                                ("20% chronological test", "predictors_periods.csv")]:
            if (input_dir / filename).exists():
                results[label]["period_scores"] = pd.read_csv(input_dir / filename)
    year_dir = input_dir / "year"
    if evaluation in ["year", "both"] and (year_dir / "comparison_details.json").exists():
        results["One-year training"] = {
            "details": json.loads((year_dir / "comparison_details.json").read_text(encoding="utf-8")),
            "summary": pd.read_csv(year_dir / "predictors_comparison.csv"),
            "predictions": read_hourly(year_dir / "predictors_hourly.csv"),
            "period_scores": pd.read_csv(year_dir / "predictors_periods.csv"),
            "eligible_data": read_hourly(year_dir / "eligible_hours.csv"),
        }
    if not results:
        raise ValueError("No saved evaluations. Run python -m src.predict.predictors_comparator first.")
    return results, read_hourly(input_dir / "hourly_coverage.csv")


def save_python_graphs(results, hourly, output_dir, show=False) -> list:
    """Save separate PNG graphs and optionally display zoomable Matplotlib windows."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    primary = results.get("One-year training", list(results.values())[-1])
    details = primary["details"]
    quality = details["data_quality"]
    unit = details["power_unit"]
    figures = []

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    accepted = int(hourly["accepted"].sum())
    excluded = len(hourly) - accepted
    axes[0].pie([accepted, excluded], labels=[f"Accepted: {accepted:,}", f"Excluded: {excluded:,}"],
                autopct="%.2f%%", colors=["#168578", "#c55845"], startangle=90)
    axes[0].set_title("Percentage of candidate hours")
    counts = hourly.groupby(["valid_samples", "accepted"]).size().reset_index(name="hours")
    axes[1].bar(counts["valid_samples"], counts["hours"],
                color=counts["accepted"].map({True: "#168578", False: "#c55845"}))
    axes[1].axvline(quality["minimum_valid_samples_per_hour"] - 0.5, color="gray", linestyle="--")
    axes[1].set(title="Readings available in each hour", xlabel="Valid readings", ylabel="Candidate hours",
                xticks=range(quality["expected_samples_per_hour"] + 1))
    figures.append(("data_coverage", figure))

    figure, axis = plt.subplots(figsize=(12, 5), layout="constrained")
    periods = []
    for label, result in results.items():
        info = result["details"]
        if label == "Cross-validation":
            for fold in info["cross_validation"]["folds"]:
                periods.append((f"CV fold {fold['fold']}", fold, "validation"))
        else:
            periods.append((label, info, "testing"))
    for row, (label, info, later) in enumerate(periods):
        for prefix, color, legend in [("training", "#168578", "Training"), (later, "#d48a32", "Validation / test")]:
            start = pd.Timestamp(info[prefix + "_start_utc"]).tz_convert("UTC").tz_localize(None)
            end = pd.Timestamp(info[prefix + "_end_utc"]).tz_convert("UTC").tz_localize(None)
            # Matplotlib's date axis uses a numeric count of days.
            start_number = float(mdates.date2num(start.to_pydatetime()))
            axis.barh(row, (end - start).total_seconds() / 86400, left=start_number,
                      color=color, label=legend if row == 0 else None)
    axis.set_yticks(range(len(periods)), [period[0] for period in periods])
    axis.invert_yaxis()
    axis.xaxis_date()
    axis.set(title="Training always precedes validation/test — no random folds", xlabel="UTC date")
    axis.legend()
    figure.autofmt_xdate()
    figures.append(("fold_periods", figure))

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    tables = []
    for label, result in results.items():
        table = result["summary"].copy()
        table["experiment"] = label
        tables.append(table)
    all_scores = pd.concat(tables, ignore_index=True).dropna(subset=["mae"])
    for axis, metric in zip(axes, ["mae", "rmse"]):
        all_scores.pivot(index="model", columns="experiment", values=metric).plot.bar(ax=axis, rot=15)
        axis.set(title=metric.upper() + " — lower is better", xlabel="Method", ylabel=f"Error ({unit})")
        axis.legend(fontsize=8)
    figures.append(("model_errors", figure))

    if "eligible_data" in primary:
        data = primary["eligible_data"]
        dates = (data.index - pd.Timedelta(nanoseconds=1)).tz_convert(details["timezone_for_day_split"])
        monthly = pd.DataFrame({"month": dates.strftime("%Y-%m"), "phase": "Training", "hours": 1}, index=data.index)
        monthly.loc[monthly.index.isin(primary["predictions"].index), "phase"] = "Test"
        counts = monthly.groupby(["month", "phase"])["hours"].sum().unstack(fill_value=0)
        figure, axis = plt.subplots(figsize=(12, 4.5), layout="constrained")
        counts.reindex(columns=["Training", "Test"], fill_value=0).plot.bar(
            ax=axis, stacked=True, color=["#168578", "#d48a32"], rot=45)
        axis.set(title="Seasonal coverage: eligible hours by month", xlabel="Local month", ylabel="Eligible hours")
        figures.append(("seasonal_coverage", figure))

    if "period_scores" in primary:
        scores = primary["period_scores"]
        monthly = scores.loc[(scores["grouping"] == "month") & scores["daylight_mae"].notna()]
        if not monthly.empty:
            figure, axis = plt.subplots(figsize=(10, 4.5), layout="constrained")
            monthly.pivot(index="period", columns="model", values="daylight_mae").plot(ax=axis, marker="o")
            axis.set(title="Daylight prediction errors by test month", xlabel="Local test month",
                     ylabel=f"Daylight MAE ({unit}); lower is better")
            figures.append(("monthly_daylight_errors", figure))

    predictions = primary["predictions"]
    methods = [name for name in ["linear", "random_forest", "gradient_boosting", "pvlib"] if name in predictions]
    # Add NaN rows at missing hours so lines never bridge telemetry gaps.
    times = pd.date_range(predictions.index.min(), predictions.index.max(), freq="1h")
    series = predictions.reindex(times)
    figure, axes = plt.subplots(len(methods), 1, figsize=(12, 2.8 * len(methods)),
                                sharex=True, squeeze=False, layout="constrained")
    for axis, method in zip(axes[:, 0], methods):
        axis.plot(times, series["observed_power"], label="Observed", color="#183136", linewidth=1)
        axis.plot(times, series[method], label=method.replace("_", " "), color="#d48a32", linewidth=0.9)
        axis.set(ylabel=f"Power ({unit})", title=method.replace("_", " ").title())
        axis.legend(loc="upper right")
    axes[-1, 0].set_xlabel("UTC interval end")
    figure.suptitle("Later test predictions — missing hours remain blank")
    figures.append(("test_predictions", figure))

    paths = []
    for name, figure in figures:
        path = output_dir / (name + ".png")
        figure.savefig(path, dpi=160)
        paths.append(path)
    if show:
        plt.show()
    for name, figure in figures:
        plt.close(figure)
    return paths


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=root / "data/private/comparison")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--show", action="store_true", help="Display Matplotlib windows with zoom/pan controls.")
    arguments = parser.parse_args()
    try:
        results, hourly = load_results(arguments.input_dir)
        paths = save_python_graphs(results, hourly, arguments.output_dir or arguments.input_dir / "plots", arguments.show)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"Plotting stopped: {error}\n")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
