"""Check shared holdout hours, unit safety and table export on synthetic data."""

import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import src.predict.predictors_comparator as comparator
import src.predict.data_preparation as preparation
from src.predict.predictor_models.gradient_boosting_predictor import (
    fit_gradient_boosting, predict_gradient_boosting,
)


def example_data(days=14):
    times = pd.date_range("2026-03-20T01:00Z", periods=days * 24, freq="1h", name="time")
    radiation = np.maximum(0, np.sin((times.hour.to_numpy() - 6) * np.pi / 12)) * 800
    weather = pd.DataFrame({
        "shortwave_radiation": radiation,
        "temperature_2m": np.linspace(0, 15, len(times)),
        "wind_speed_10m": np.full(len(times), 2.0),
    }, index=times)
    hourly = pd.DataFrame({"generation_power": radiation * 0.005}, index=times)
    return hourly, weather


class ComparatorTests(unittest.TestCase):
    def test_year_split_uses_calendar_anniversary_and_local_midnight(self):
        times = pd.date_range("2024-02-29T01:00", periods=367 * 24, freq="1h", tz="Europe/Andorra")
        data = pd.DataFrame({"generation_power": 2.0}, index=times.tz_convert("UTC"))
        before = data.copy()
        train, test, start, end = comparator.split_one_year(data.iloc[::-1])
        self.assertEqual(start, pd.Timestamp("2024-02-29", tz="Europe/Andorra"))
        self.assertEqual(end, pd.Timestamp("2025-02-28", tz="Europe/Andorra"))
        self.assertEqual(train.index.max(), end.tz_convert("UTC"))
        self.assertEqual(test.index.min(), end.tz_convert("UTC") + pd.Timedelta(hours=1))
        self.assertFalse(train.index.isin(test.index).any())
        pd.testing.assert_frame_equal(data, before)
        with self.assertRaisesRegex(ValueError, "one calendar year"):
            comparator.split_one_year(data.iloc[:24])
        with self.assertRaisesRegex(ValueError, "cannot precede"):
            comparator.split_one_year(data, training_start="2024-01-01")

    def test_full_year_fitting_never_uses_extra_test_targets(self):
        hourly, weather = example_data(days=380)
        first = comparator.compare_one_year(hourly, weather)
        changed = hourly.copy()
        changed.loc[first[1].index, "generation_power"] += 100
        second = comparator.compare_one_year(changed, weather)
        pd.testing.assert_frame_equal(first[1].drop(columns="observed_power"),
                                      second[1].drop(columns="observed_power"))
        self.assertLess(first[2]["training_end_utc"], first[2]["testing_start_utc"])
        self.assertNotEqual(first[0].iloc[0]["mae"], second[0].iloc[0]["mae"])

    def test_period_scores_group_midnight_by_previous_local_day(self):
        times = pd.DatetimeIndex(["2026-03-01T00:00", "2026-03-01T01:00"], tz="Europe/Andorra").tz_convert("UTC")
        weather = pd.DataFrame({"shortwave_radiation": [0.0, 100.0]}, index=times)
        predictions = pd.DataFrame({"observed_power": [1.0, 3.0], "linear": [2.0, 5.0]}, index=times)
        scores = comparator.score_periods(predictions, weather, "native")
        linear_scores = scores[scores["model"] == "linear"]
        winter = linear_scores[(linear_scores["grouping"] == "season") & (linear_scores["period"] == "winter")].iloc[0]
        spring = linear_scores[(linear_scores["grouping"] == "season") & (linear_scores["period"] == "spring")].iloc[0]
        self.assertEqual(winter["mae"], 1)
        self.assertEqual(winter["daylight_observations"], 0)
        self.assertTrue(pd.isna(winter["daylight_mae"]))
        self.assertEqual(spring["daylight_mae"], 2)
        self.assertTrue(pd.isna(spring["r_squared"]))
        self.assertEqual(set(linear_scores.loc[linear_scores["grouping"] == "month", "period"]), {"2026-02", "2026-03"})

    def test_metrics_known_errors_and_constant_observations(self):
        metrics = comparator.calculate_metrics([1, 2, 3], [2, 2, 1])
        self.assertEqual(metrics["mae"], 1)
        self.assertAlmostEqual(metrics["rmse"], np.sqrt(5 / 3))
        self.assertEqual(metrics["r_squared"], -1.5)
        self.assertAlmostEqual(metrics["mean_bias"], -1 / 3)
        self.assertEqual(metrics["observations"], 3)
        metrics = comparator.calculate_metrics([1, 1], [1, 2])
        self.assertEqual(metrics["mae"], 0.5)
        self.assertIsNone(metrics["r_squared"])

    def test_metrics_reject_empty_mismatched_and_nonfinite_inputs(self):
        for observed, predicted in [
            ([], []), ([1, 2], [1]), ([[1, 2]], [[1, 2]]),
            ([1, np.nan], [1, 2]), ([1, 2], [1, np.inf]),
        ]:
            with self.subTest(observed=observed, predicted=predicted):
                with self.assertRaises(ValueError):
                    comparator.calculate_metrics(observed, predicted)

    def test_shared_hours_metrics_and_input_preservation(self):
        hourly, weather = example_data()
        # An incomplete observation must disappear for every model.
        hourly.iloc[-5, 0] = np.nan
        before_hourly, before_weather = hourly.copy(), weather.copy()
        summary, predictions, details = comparator.compare_predictors(hourly, weather)
        expected = preparation.build_training_data(hourly, weather)
        train, test = preparation.split_chronologically(expected)
        pd.testing.assert_index_equal(predictions.index, test.index)
        self.assertEqual(details["training_rows"], len(train))
        self.assertEqual(len(summary), 4)
        self.assertTrue((summary.iloc[:3]["observations"] == len(test)).all())
        for name in ["linear", "random_forest", "gradient_boosting"]:
            expected_mae = np.mean(np.abs(predictions[name] - test["generation_power"]))
            self.assertAlmostEqual(summary.set_index("model").loc[name, "mae"], expected_mae)
            self.assertTrue((predictions.loc[test["shortwave_radiation"] == 0, name] == 0).all())
        self.assertIn("unconfirmed", summary.iloc[-1]["status"])
        self.assertNotIn("predicted_energy_kwh", summary)
        pd.testing.assert_frame_equal(hourly, before_hourly)
        pd.testing.assert_frame_equal(weather, before_weather)

    def test_test_targets_do_not_change_fitted_predictions(self):
        hourly, weather = example_data()
        _, first, _ = comparator.compare_predictors(hourly, weather)
        changed = hourly.copy()
        changed.loc[first.index, "generation_power"] += 1000
        _, second, _ = comparator.compare_predictors(changed, weather)
        pd.testing.assert_frame_equal(first.drop(columns="observed_power"),
                                      second.drop(columns="observed_power"))

    def test_kw_energy_and_missing_pvlib_weather(self):
        hourly, weather = example_data()
        summary, predictions, _ = comparator.compare_predictors(hourly, weather, power_unit="kW")
        self.assertIn("missing weather columns", summary.iloc[-1]["status"])
        for name in ["linear", "random_forest", "gradient_boosting"]:
            self.assertAlmostEqual(summary.set_index("model").loc[name, "predicted_energy_kwh"],
                                   predictions[name].sum())

    def test_pvlib_uses_identical_hours_and_aligns_timezones(self):
        hourly, weather = example_data()
        weather["direct_normal_irradiance"] = weather["shortwave_radiation"]
        weather["diffuse_radiation"] = 0.0
        weather["pressure"] = 75000.0

        def fake_pvlib(weather_rows, interval_minutes):
            self.assertEqual(interval_minutes, 60)
            self.assertIn("direct_normal_irradiance", weather_rows)
            self.assertTrue((weather_rows["pressure"] == 75000).all())
            return pd.DataFrame({"generation_power": weather_rows["shortwave_radiation"].to_numpy() * 0.005},
                                index=weather_rows.index.tz_convert("Europe/Andorra"))

        fake_module = types.SimpleNamespace(predict_pvlib=fake_pvlib)
        with patch.dict("sys.modules", {"src.predict.predictor_models.pvlib_predictor": fake_module}):
            summary, predictions, _ = comparator.compare_predictors(hourly, weather, power_unit="kW")
        self.assertAlmostEqual(summary.iloc[-1]["mae"], 0)
        self.assertEqual(summary.iloc[-1]["observations"], len(predictions))
        self.assertIn("example equipment", summary.iloc[-1]["status"])

    def test_csv_html_and_metadata_export(self):
        hourly, weather = example_data()
        summary, predictions, details = comparator.compare_predictors(hourly, weather)
        details["weather_source"] = "synthetic <weather>"
        with tempfile.TemporaryDirectory() as folder:
            comparator.save_tables(summary, predictions, details, folder)
            root = Path(folder)
            self.assertEqual(len(pd.read_csv(root / "predictors_comparison.csv")), 4)
            self.assertEqual(len(pd.read_csv(root / "predictors_hourly.csv")), len(predictions))
            document = (root / "predictors_comparison.html").read_text(encoding="utf-8")
            self.assertEqual(document.count("<table"), 2)
            self.assertIn("synthetic &lt;weather&gt;", document)
            self.assertIn("unconfirmed", document)
            self.assertEqual(json.loads((root / "comparison_details.json").read_text())["testing_rows"],
                             len(predictions))

    def test_boosting_rejects_missing_weather_and_preserves_physical_units(self):
        hourly, weather = example_data()
        train = preparation.build_training_data(hourly, weather)
        model = fit_gradient_boosting(train, power_unit="kW")
        result = predict_gradient_boosting(weather, model)
        np.testing.assert_array_equal(result["generation_kwh"], result["generation_kw"])
        self.assertTrue((result["generation_power"] >= 0).all())
        bad_weather = weather.copy()
        bad_weather.iloc[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "missing"):
            predict_gradient_boosting(bad_weather, model)

    def test_expanding_folds_keep_local_days_and_final_test_separate(self):
        hourly, weather = example_data(days=30)
        data = preparation.build_training_data(hourly, weather)
        # Sparse hours and the March DST transition must not break day boundaries.
        data = data.iloc[::3]
        development, test = preparation.split_chronologically(data)
        before = development.copy()
        splits = comparator.make_validation_splits(development.iloc[::-1])
        previous_train = pd.DatetimeIndex([], tz="UTC", name="time")
        validation_times = []
        for train, validation in splits:
            self.assertLess(train.index.max(), validation.index.min())
            self.assertTrue(previous_train.isin(train.index).all())
            train_days = set((train.index - pd.Timedelta(nanoseconds=1)).tz_convert("Europe/Andorra").date)
            validation_days = set((validation.index - pd.Timedelta(nanoseconds=1)).tz_convert("Europe/Andorra").date)
            self.assertFalse(train_days & validation_days)
            self.assertGreaterEqual(len(train_days), 7)
            self.assertGreaterEqual(len(validation_days), 2)
            self.assertFalse(train.index.isin(test.index).any())
            self.assertFalse(validation.index.isin(test.index).any())
            previous_train = train.index.union(validation.index)
            validation_times.extend(validation.index)
        self.assertEqual(len(validation_times), len(set(validation_times)))
        pd.testing.assert_frame_equal(development, before)

    def test_insufficient_cv_history_and_invalid_counts_fail_clearly(self):
        hourly, weather = example_data()
        data = preparation.build_training_data(hourly, weather)
        development, _ = preparation.split_chronologically(data)
        with self.assertRaisesRegex(ValueError, "development days.*Need at least 13"):
            comparator.make_validation_splits(development)
        for n_splits in [0, -1, True, 2.5]:
            with self.subTest(n_splits=n_splits):
                with self.assertRaisesRegex(ValueError, "positive integers"):
                    comparator.make_validation_splits(data, n_splits=n_splits)

    def test_cv_metrics_shared_hours_export_and_final_target_isolation(self):
        hourly, weather = example_data(days=30)
        hourly["valid_samples"] = 10
        hourly["coverage_fraction"] = 10 / 12
        # Unequal hour counts ensure pooled errors are checked against actual rows.
        hourly = hourly.drop(hourly.index[200:215])
        before = hourly.copy()
        result = comparator.cross_validate_predictors(hourly, weather)
        summary, predictions, details, cv_summary, cv_scores, cv_predictions = result
        self.assertEqual(len(cv_scores), 12)
        self.assertEqual(len(details["cross_validation"]["folds"]), 3)
        self.assertTrue((predictions["valid_samples"] == 10).all())
        self.assertTrue((cv_predictions["coverage_fraction"] == 10 / 12).all())
        self.assertFalse(cv_predictions.index.get_level_values("time").isin(predictions.index).any())
        for name in ["linear", "random_forest", "gradient_boosting"]:
            row = cv_summary.set_index("model").loc[name]
            expected = comparator.calculate_metrics(cv_predictions["observed_power"], cv_predictions[name])
            self.assertAlmostEqual(row["rmse"], expected["rmse"])
            self.assertEqual(row["observations"], len(cv_predictions))
            self.assertEqual(row["folds_evaluated"], 3)
            fold_errors = cv_scores.loc[cv_scores["model"] == name, "mae"]
            self.assertAlmostEqual(row["mae_fold_mean"], fold_errors.mean())
            self.assertAlmostEqual(row["mae_fold_std"], np.std(fold_errors))
        changed = hourly.copy()
        changed.loc[predictions.index, "generation_power"] += 1000
        second = comparator.cross_validate_predictors(changed, weather)
        for position in [3, 4, 5]:
            pd.testing.assert_frame_equal(result[position], second[position])
        pd.testing.assert_frame_equal(predictions.drop(columns="observed_power"),
                                      second[1].drop(columns="observed_power"))
        pd.testing.assert_frame_equal(hourly, before)
        details["weather_source"] = "synthetic weather"
        with tempfile.TemporaryDirectory() as folder:
            comparator.save_tables(summary, predictions, details, folder,
                                   cv_summary, cv_scores, cv_predictions)
            root = Path(folder)
            self.assertEqual(len(pd.read_csv(root / "predictors_cv_summary.csv")), 4)
            self.assertEqual(len(pd.read_csv(root / "predictors_cv_folds.csv")), 12)
            saved = pd.read_csv(root / "predictors_cv_hourly.csv")
            self.assertEqual(len(saved), len(cv_predictions))
            self.assertEqual(saved["fold"].nunique(), 3)
            document = (root / "predictors_comparison.html").read_text(encoding="utf-8")
            self.assertIn("Cross-validation results", document)
            self.assertIn("Final test results", document)
            self.assertEqual(document.count("<table"), 5)

    def test_validation_targets_do_not_leak_into_their_own_fold(self):
        hourly, weather = example_data(days=30)
        first = comparator.cross_validate_predictors(hourly, weather)[5]
        changed = hourly.copy()
        changed.loc[first.loc[1].index, "generation_power"] += 100
        second = comparator.cross_validate_predictors(changed, weather)[5]
        pd.testing.assert_frame_equal(first.loc[1].drop(columns="observed_power"),
                                      second.loc[1].drop(columns="observed_power"))

    def test_pvlib_cv_scores_all_folds_and_does_not_pool_partial_coverage(self):
        hourly, weather = example_data(days=30)
        weather["direct_normal_irradiance"] = weather["shortwave_radiation"]
        weather["diffuse_radiation"] = 0.0
        data = preparation.build_training_data(hourly, weather)
        development, _ = preparation.split_chronologically(data)
        splits = comparator.make_validation_splits(development)

        def fake_pvlib(rows, interval_minutes):
            return pd.DataFrame({"generation_power": rows["shortwave_radiation"] * 0.005})

        fake_module = types.SimpleNamespace(predict_pvlib=fake_pvlib)
        with patch.dict("sys.modules", {"src.predict.predictor_models.pvlib_predictor": fake_module}):
            first = comparator.cross_validate_predictors(hourly, weather, power_unit="kW")
            weather.loc[splits[1][1].index[0], "diffuse_radiation"] = np.nan

            def reject_missing_pvlib(rows, interval_minutes):
                if rows.isna().any().any():
                    raise ValueError("missing irradiance")
                return fake_pvlib(rows, interval_minutes)

            fake_module.predict_pvlib = reject_missing_pvlib
            second = comparator.cross_validate_predictors(hourly, weather, power_unit="kW")
        pvlib_summary = first[3].set_index("model").loc["pvlib"]
        self.assertEqual(pvlib_summary["folds_evaluated"], 3)
        self.assertAlmostEqual(pvlib_summary["rmse"], 0)
        self.assertEqual(pvlib_summary["observations"], len(first[5]))
        partial = second[3].set_index("model").loc["pvlib"]
        self.assertEqual(partial["folds_evaluated"], 2)
        self.assertTrue(pd.isna(partial["rmse"]))
        self.assertIn("unavailable in one or more folds", partial["status"])


if __name__ == "__main__":
    unittest.main()
