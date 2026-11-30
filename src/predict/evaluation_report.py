"""Terminal tables and plot export helpers for chronological evaluations."""

import contextlib
import io
from pathlib import Path

import pandas as pd


def local_date(stamp, timezone):
    """Show the local day represented by an interval-ending timestamp."""
    return str((pd.Timestamp(stamp) - pd.Timedelta(nanoseconds=1)).tz_convert(timezone).date())


def print_report(results, quality):
    """State denominators explicitly: candidate hours differ from source records."""
    print("\nSOLAR MODEL EVALUATION")
    print(f"Power units: {quality['output_power_unit']}. Historical weather; not issued day-ahead forecasts.")
    print("\nDATA COVERAGE")
    print(f"Hourly rule: at least {quality['minimum_valid_samples_per_hour']}/"
          f"{quality['expected_samples_per_hour']} valid readings; average available readings, no filling.")
    print(f"Accepted: {quality['accepted_hours']:,} / {quality['hours_in_range']:,} candidate hours.")
    print(f"Excluded: {quality['excluded_hours']:,} hours ({quality['excluded_hours_percent']:.2f}% of candidate hours).")
    print(f"Fully sampled: {quality['complete_hours']:,}; accepted partial hours: {quality['partial_hours_accepted']:,}.")
    print(f"Source records not used in accepted averages: {quality['raw_rows_not_used_in_accepted_hours']:,} / "
          f"{quality['raw_rows']:,} ({quality['raw_rows_not_used_percent']:.2f}% of downloaded records).")
    print("Absent readings are not downloaded records; the two percentages have different denominators.")
    columns = ["model", "mae", "rmse", "r_squared", "daylight_mae", "observations"]
    for label, result in results.items():
        details = result["details"]
        timezone = details["timezone_for_day_split"]
        print(f"\n{label.upper()}")
        if label == "Cross-validation":
            print("Folds follow time order; there is no random selection or shuffling.")
            for fold in details["cross_validation"]["folds"]:
                print(f"Fold {fold['fold']}: train "
                      f"{local_date(fold['training_start_utc'], timezone)} to "
                      f"{local_date(fold['training_end_utc'], timezone)} ({fold['training_rows']:,} hours); "
                      f"validate {local_date(fold['validation_start_utc'], timezone)} to "
                      f"{local_date(fold['validation_end_utc'], timezone)} ({fold['validation_rows']:,} hours).")
            print("Early folds have less than a year's training and do not cover every season.")
        else:
            print(f"Train: {local_date(details['training_start_utc'], timezone)} to "
                  f"{local_date(details['training_end_utc'], timezone)} ({details['training_rows']:,} hours).")
            print(f"Test:  {local_date(details['testing_start_utc'], timezone)} to "
                  f"{local_date(details['testing_end_utc'], timezone)} ({details['testing_rows']:,} hours).")
        print(f"Accepted hours excluded by missing/invalid weather: {details['hours_without_weather']:,} "
              f"({details['hours_without_weather_percent']:.2f}% of accepted hours).")
        print(result["summary"][columns].to_string(index=False, na_rep="-", float_format=lambda x: f"{x:.3f}"))
        unavailable = result["summary"].loc[result["summary"]["observations"].isna(), ["model", "status"]]
        if not unavailable.empty:
            print(unavailable.to_string(index=False))
        if label == "One-year training":
            print("\nTEST BY MONTH AND SEASON (local interval dates)")
            scores = result["period_scores"]
            selected = scores.loc[scores["observations"].notna(),
                                  ["grouping", "period", "model", "observations", "daylight_observations", "mae", "daylight_mae"]]
            print(selected.to_string(index=False, na_rep="-", float_format=lambda x: f"{x:.3f}"))
            print(details["seasonality_note"])
    print("\nExperiments overlap historical data. Their scores are not independent confirmations.")


def save_terminal_report(results, quality, output_dir):
    """Print the report and retain the same text next to the figures."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        print_report(results, quality)
    document = buffer.getvalue()
    print(document, end="")
    (Path(output_dir) / "evaluation_report.txt").write_text(document, encoding="utf-8")


def save_graphs(results, hourly, output_dir):
    """Use Plotly Express for readable, interactive, offline graphs."""
    import plotly.express as px

    figures = []
    coverage = hourly.groupby(["valid_samples", "accepted"]).size().reset_index(name="hours")
    coverage["status"] = coverage["accepted"].map({True: "Accepted", False: "Excluded"})
    quality = next(iter(results.values()))["details"]["data_quality"]
    figures.append(px.bar(coverage, x="valid_samples", y="hours", color="status",
                          title=f"Hourly data coverage — {quality['minimum_valid_samples_per_hour']}/"
                                f"{quality['expected_samples_per_hour']} or more readings accepted",
                          labels={"valid_samples": "Valid readings per hour", "hours": "Number of candidate hours"},
                          color_discrete_map={"Accepted": "#168578", "Excluded": "#c55845"}))
    periods = []
    for label, result in results.items():
        details = result["details"]
        if label == "Cross-validation":
            for fold in details["cross_validation"]["folds"]:
                for phase, prefix in [("Training", "training"), ("Validation", "validation")]:
                    periods.append({"experiment": f"CV fold {fold['fold']}", "phase": phase,
                                    "start": fold[prefix + "_start_utc"], "end": fold[prefix + "_end_utc"]})
        else:
            for phase, prefix in [("Training", "training"), ("Test", "testing")]:
                periods.append({"experiment": label, "phase": phase,
                                "start": details[prefix + "_start_utc"], "end": details[prefix + "_end_utc"]})
    timeline = pd.DataFrame(periods)
    for column in ["start", "end"]:
        timeline[column] = pd.to_datetime(timeline[column], utc=True)
    figure = px.timeline(timeline, x_start="start", x_end="end", y="experiment", color="phase",
                         title="Chronological periods — no random folds (timestamps in UTC)")
    figure.update_yaxes(autorange="reversed")
    figures.append(figure)
    tables = []
    for label, result in results.items():
        table = result["summary"].copy()
        table["experiment"] = label
        tables.append(table)
    scores = pd.concat(tables, ignore_index=True)
    score_long = scores.melt(id_vars=["model", "experiment"], value_vars=["mae", "rmse"],
                            var_name="metric", value_name="error").dropna(subset=["error"])
    unit = next(iter(results.values()))["details"]["power_unit"]
    figures.append(px.bar(score_long, x="model", y="error", color="experiment", facet_col="metric",
                          barmode="group", title=f"Errors by experiment — lower is better ({unit})",
                          labels={"error": f"Error ({unit})"}))
    # Prefer the seasonal-cycle experiment for detailed graphs.
    primary = results.get("One-year training", list(results.values())[-1])
    if "period_scores" in primary:
        monthly = primary["period_scores"]
        monthly = monthly.loc[(monthly["grouping"] == "month") & monthly["daylight_mae"].notna()]
        figures.append(px.bar(monthly, x="period", y="daylight_mae", color="model", barmode="group",
                              hover_data=["observations", "daylight_observations"],
                              title="Daylight error by test month — only observed months are shown",
                              labels={"period": "Local month", "daylight_mae": f"Daylight MAE ({unit})"}))
    predictions = primary["predictions"]
    columns = [column for column in ["observed_power", "linear", "random_forest", "gradient_boosting", "pvlib"]
               if column in predictions]
    all_hours = pd.date_range(predictions.index.min(), predictions.index.max(), freq="1h")
    series = predictions[columns].reindex(all_hours).rename_axis("time").reset_index()
    series = series.melt(id_vars="time", var_name="series", value_name="power")
    figure = px.line(series, x="time", y="power", color="series",
                     title="Later test: observations and predictions — gaps remain blank (UTC)",
                     labels={"power": f"Hourly average power ({unit})"})
    figure.update_traces(connectgaps=False)
    figures.append(figure)
    if "One-year training" in results:
        details = primary["details"]
        # Count eligible training/test observations, not the apparent width of a date range.
        eligible = primary["eligible_data"]
        coverage = pd.DataFrame({"time": eligible.index, "hours": 1})
        local = (eligible.index - pd.Timedelta(nanoseconds=1)).tz_convert(details["timezone_for_day_split"])
        coverage["month"] = local.strftime("%Y-%m")
        coverage["period"] = "Training"
        coverage.loc[coverage["time"].isin(predictions.index), "period"] = "Test"
        coverage = coverage.groupby(["month", "period"], as_index=False)["hours"].sum()
        figures.append(px.bar(coverage, x="month", y="hours", color="period",
                              title="Seasonal coverage — eligible observations per local month"))
    parts = []
    for index, figure in enumerate(figures):
        figure.update_layout(template="plotly_white", height=430, margin=dict(l=65, r=30, t=75, b=65))
        parts.append(figure.to_html(full_html=False, include_plotlyjs=index == 0))
    document = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Solar evaluation graphs</title>
<style>body{font:16px system-ui;margin:2rem;color:#183136;background:#f5f8f8}
p{max-width:1100px;line-height:1.6}.plotly-graph-div{background:white;margin-bottom:2rem}</style>
<h1>Solar evaluation graphs</h1><p>Training and validation follow time order. A one-year training window
includes a seasonal cycle, with gaps. Early CV folds cover fewer seasons. Later test results describe
only the months observed; they do not validate every season. Errors use the recorded power unit.
These experiments reuse historical observations and are not independent confirmations of accuracy.</p>"""
    path = Path(output_dir) / "predictors_graphs.html"
    path.write_text(document + "\n".join(parts) + "</html>", encoding="utf-8")
    return path


def save_static_overview(results, hourly, output_dir):
    """Create an exportable scientific figure without a browser renderer."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    primary = results.get("One-year training", list(results.values())[-1])
    unit = primary["details"]["power_unit"]
    quality = primary["details"]["data_quality"]
    figure, axes = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")
    counts = hourly.groupby(["valid_samples", "accepted"]).size().reset_index(name="hours")
    axes[0, 0].bar(counts["valid_samples"], counts["hours"],
                   color=counts["accepted"].map({True: "#168578", False: "#c55845"}))
    axes[0, 0].set(title="Hourly coverage: green = accepted", xlabel="Valid readings per hour",
                   ylabel="Candidate hours", xticks=range(quality["expected_samples_per_hour"] + 1))
    axes[0, 0].axvline(quality["minimum_valid_samples_per_hour"] - 0.5,
                       color="#526268", linestyle="--", linewidth=1)
    if "eligible_data" in primary:
        data = primary["eligible_data"]
        dates = (data.index - pd.Timedelta(nanoseconds=1)).tz_convert(primary["details"]["timezone_for_day_split"])
        monthly = pd.DataFrame({"month": dates.strftime("%Y-%m"), "phase": "Training", "hours": 1}, index=data.index)
        monthly.loc[monthly.index.isin(primary["predictions"].index), "phase"] = "Test"
        monthly = monthly.groupby(["month", "phase"])["hours"].sum().unstack(fill_value=0)
        monthly.reindex(columns=["Training", "Test"], fill_value=0).plot.bar(
            stacked=True, ax=axes[0, 1], color=["#168578", "#d48a32"], rot=55)
        axes[0, 1].set(title="Seasonal coverage: a full year has gaps", xlabel="Local calendar month", ylabel="Eligible hours")
    else:
        details = primary["details"]
        axes[0, 1].bar(["Training", "Test"], [details["training_rows"], details["testing_rows"]],
                       color=["#168578", "#d48a32"])
        axes[0, 1].set(title="Chronological final split", ylabel="Eligible hours")
    scores = primary["summary"].dropna(subset=["mae"]).set_index("model")
    scores[["mae", "daylight_mae"]].rename(columns={"mae": "All hours", "daylight_mae": "Daylight"}).plot.bar(
        ax=axes[1, 0], color=["#168578", "#d48a32"], rot=0)
    axes[1, 0].set(title="Later test errors after training", xlabel="Method", ylabel=f"MAE ({unit}); lower is better")
    axes[1, 0].set_xticklabels([name.replace("_", "\n") for name in scores.index])
    monthly_scores = primary.get("period_scores", pd.DataFrame())
    if not monthly_scores.empty:
        monthly_scores = monthly_scores.loc[(monthly_scores["grouping"] == "month") & monthly_scores["daylight_mae"].notna()]
    if monthly_scores.empty:
        axes[1, 1].text(0.5, 0.5, "No daylight scores available", ha="center", va="center",
                         transform=axes[1, 1].transAxes)
    else:
        monthly_scores.pivot(index="period", columns="model", values="daylight_mae").plot(
            ax=axes[1, 1], marker="o", rot=0)
    axes[1, 1].set(title="Daylight error differs across observed months", xlabel="Local test month", ylabel=f"Daylight MAE ({unit})")
    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    title = "One-year training and later testing" if "One-year training" in results else "Chronological model evaluation"
    figure.suptitle(title + " — seasonal coverage and errors", fontsize=17)
    path = Path(output_dir) / "predictors_overview.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path
