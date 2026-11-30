"""Regression checks for evaluation, time alignment, and saved reports."""

import contextlib
import importlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import src.predict.data_preparation as preparation
import src.predict.evaluation_report as report
import src.predict.plot_evaluation as plots
import src.predict.predictors_comparator as comparator
import src.predict.predictor_models.linear_predictor as linear
from test_predictors_comparator import example_data


class PreparationRegressionTests(unittest.TestCase):
    def test_local_autumn_weather_matches_utc_for_all_learned_models(self):
        hourly, weather = example_data()
        weather.index = pd.date_range("2026-10-20", periods=len(weather), freq="h", tz="Europe/Andorra")
        hourly.index = weather.index
        local_before = weather.copy()
        utc_weather, utc_hourly = weather.copy(), hourly.copy()
        utc_weather.index = utc_weather.index.tz_convert("UTC")
        utc_hourly.index = utc_hourly.index.tz_convert("UTC")
        local = comparator.compare_predictors(hourly, weather)
        utc = comparator.compare_predictors(utc_hourly, utc_weather)
        pd.testing.assert_frame_equal(local[0], utc[0])
        pd.testing.assert_frame_equal(local[1], utc[1])
        pd.testing.assert_frame_equal(weather, local_before)

    def test_invalid_observations_cannot_enter_test_metrics(self):
        hourly, weather = example_data()
        hourly = hourly.astype({"generation_power": object})
        hourly.iloc[-4:, 0] = [np.inf, -1, "invalid", "2.5"]
        before = hourly.copy()
        data = preparation.build_training_data(hourly, weather)
        self.assertFalse(data.index.isin(hourly.index[-4:-1]).any())
        self.assertEqual(data.loc[hourly.index[-1], "generation_power"], 2.5)
        summary, predictions, _ = comparator.compare_predictors(hourly, weather)
        self.assertTrue(np.isfinite(summary.iloc[:3]["rmse"]).all())
        self.assertFalse(predictions.index.isin(hourly.index[-4:-1]).any())
        pd.testing.assert_frame_equal(hourly, before)

    def test_invalid_observation_timestamps_are_rejected_before_joining(self):
        hourly, weather = example_data()
        bad = hourly.copy()
        bad.index = bad.index.tz_localize(None)
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            preparation.build_training_data(bad, weather)
        bad.index = hourly.index + pd.Timedelta(minutes=15)
        with self.assertRaisesRegex(ValueError, "hourly observations"):
            preparation.build_training_data(bad, weather)
        bad = pd.concat([hourly, hourly.iloc[:1]])
        with self.assertRaisesRegex(ValueError, "unique"):
            preparation.build_training_data(bad, weather)

    def test_linear_rejects_unconverted_unit_labels(self):
        hourly, weather = example_data()
        train = preparation.build_training_data(hourly, weather)
        for unit in ["W", "MW", None]:
            with self.subTest(unit=unit), self.assertRaisesRegex(ValueError, "convert"):
                linear.fit_linear(train, power_unit=unit)

    def test_csv_aliases_prefer_canonical_names_and_accept_iso_variations(self):
        weather = pd.DataFrame({
            "time": ["2026-10-25T02:00:00+02:00", "2026-10-25T02:00:00.000+01:00"],
            "ghi": [999, 999], "shortwave_radiation": [0, 1],
            "temp_air": [3, 4], "wind_speed": [1, 2],
        })
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "weather.csv"
            weather.to_csv(path, index=False)
            result = comparator.read_weather(path)
            self.assertTrue(result.columns.is_unique)
            self.assertEqual(result["shortwave_radiation"].tolist(), [0, 1])


class ComparatorRegressionTests(unittest.TestCase):
    def test_night_only_and_unavailable_methods_keep_a_complete_schema(self):
        times = pd.date_range("2026-01-01T01:00Z", periods=3, freq="h")
        weather = pd.DataFrame({"shortwave_radiation": 0.0}, index=times)
        predictions = pd.DataFrame({"observed_power": 0.0, "linear": 0.0}, index=times)
        scores = comparator.score_predictions(weather, predictions, "kW", "unavailable: no weather")
        self.assertTrue(scores["daylight_mae"].isna().all())
        self.assertEqual(scores.loc[0, "observations"], 3)
        self.assertEqual(scores.loc[0, "predicted_energy_kwh"], 0)
        self.assertTrue(scores.iloc[1:]["observations"].isna().all())
        self.assertTrue(scores.iloc[1:]["status"].str.startswith("unavailable").all())
        missing = comparator.score_predictions(weather, predictions.drop(columns="linear"), "native", "unavailable")
        self.assertTrue(missing["observations"].isna().all())
        self.assertTrue(missing["mae"].isna().all())

    def test_nonfinite_predictions_are_unavailable_and_weather_aligns_by_time(self):
        hourly, weather = example_data()
        predictions = pd.DataFrame({"observed_power": hourly["generation_power"],
                                    "linear": hourly["generation_power"], "pvlib": np.inf})
        scores = comparator.score_predictions(weather.iloc[::-1], predictions, "kW", "example equipment")
        self.assertEqual(scores.loc[0, "daylight_mae"], 0)
        self.assertTrue(pd.isna(scores.loc[3, "mae"]))
        self.assertTrue(scores.loc[3, "status"].startswith("unavailable"))
        with self.assertRaisesRegex(ValueError, "cover every prediction"):
            comparator.score_predictions(weather.iloc[1:], predictions, "kW", "example equipment")

    def test_direct_evaluation_rejects_training_overlap_and_invalid_test_targets(self):
        hourly, weather = example_data()
        data = preparation.build_training_data(hourly, weather)
        with self.assertRaisesRegex(ValueError, "precede"):
            comparator.evaluate_split(data.iloc[:100], data.iloc[50:150], weather, "native", "UTC")
        bad_test = data.iloc[100:150].copy()
        bad_test.iloc[0, bad_test.columns.get_loc("generation_power")] = -1
        with self.assertRaisesRegex(ValueError, "non-negative"):
            comparator.evaluate_split(data.iloc[:100], bad_test, weather, "native", "UTC")

    def test_cli_saves_reloadable_cv_periods_and_ignores_stale_year_results(self):
        # Use real input CSVs and model fits, exercising the command's full table path.
        hourly, weather = example_data(days=30)
        samples = pd.DataFrame({
            "station_id": "test", "timestamp_utc": pd.date_range(
                hourly.index.min() - pd.Timedelta(hours=1), periods=len(hourly) * 12, freq="5min"),
            "generationPower": np.repeat(hourly["generation_power"].to_numpy(), 12),
        })
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            samples.to_csv(root / "energy.csv", index=False)
            weather.to_csv(root / "weather.csv")
            output = root / "comparison"
            # An incomplete old year folder must not be read by the new CV run.
            (output / "year").mkdir(parents=True)
            (output / "year" / "comparison_details.json").write_text("{}")
            argv = ["comparator", "--energy-csv", str(root / "energy.csv"), "--weather-csv",
                    str(root / "weather.csv"), "--output-dir", str(output),
                    "--evaluation", "cross-validation", "--skip-graphs"]
            with patch("sys.argv", argv), contextlib.redirect_stdout(io.StringIO()):
                comparator.main()
            results, saved_hourly = plots.load_results(output)
            self.assertEqual(set(results), {"Cross-validation", "20% chronological test"})
            for result in results.values():
                self.assertIn("period_scores", result)
                self.assertFalse(result["period_scores"].empty)
            self.assertEqual(len(saved_hourly), len(hourly))
            self.assertEqual(json.loads((output / "evaluation_run.json").read_text())["evaluation"], "cross-validation")
            paths = plots.save_python_graphs(results, saved_hourly, output / "plots")
            self.assertIn("monthly_daylight_errors.png", [path.name for path in paths])
            self.assertTrue(all(path.stat().st_size > 0 for path in paths))

    def test_night_only_report_and_overview_with_non_five_minute_sampling(self):
        hourly, weather = example_data()
        data = preparation.build_training_data(hourly, weather)
        train = data.iloc[:200]
        test = data.loc[(data.index > train.index.max()) & (data["shortwave_radiation"] == 0)]
        summary, predictions, details = comparator.evaluate_split(train, test, weather, "native", "UTC")
        quality = {
            "output_power_unit": "native", "expected_samples_per_hour": 4,
            "minimum_valid_samples_per_hour": 4, "accepted_hours": len(hourly),
            "hours_in_range": len(hourly), "excluded_hours": 0, "excluded_hours_percent": 0,
            "complete_hours": len(hourly), "partial_hours_accepted": 0,
            "raw_rows_not_used_in_accepted_hours": 0, "raw_rows": len(hourly) * 4,
            "raw_rows_not_used_percent": 0,
        }
        details.update(data_quality=quality, hours_without_weather=0, hours_without_weather_percent=0)
        result = {"summary": summary, "predictions": predictions, "details": details,
                  "period_scores": comparator.score_periods(predictions, weather, "native")}
        hourly = hourly.assign(valid_samples=4, accepted=True)
        with tempfile.TemporaryDirectory() as folder:
            results = {"20% chronological test": result}
            with contextlib.redirect_stdout(io.StringIO()):
                report.save_terminal_report(results, quality, folder)
            overview = report.save_static_overview(results, hourly, folder)
            self.assertGreater(overview.stat().st_size, 0)
            self.assertTrue(plots.save_python_graphs(results, hourly, Path(folder) / "plots"))


if __name__ == "__main__":
    unittest.main()
