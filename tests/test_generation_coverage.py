"""Check the 10/12 hourly coverage rule on synthetic readings."""

import unittest

import numpy as np
import pandas as pd

import src.predict.data_preparation as preparation


class GenerationCoverageTests(unittest.TestCase):
    def test_complete_hours_missing_hours_and_interval_ends(self):
        times = pd.date_range("2026-04-01", periods=36, freq="5min", tz="UTC")
        data = pd.DataFrame({"station_id": "test", "timestamp_utc": times, "generationPower": 1000.0})
        data.iloc[12, data.columns.get_loc("generationPower")] = np.nan
        data.iloc[24:, data.columns.get_loc("generationPower")] = 0
        before = data.copy(deep=True)
        hourly, report = preparation.prepare_generation(data, "W")
        self.assertEqual(hourly.index[0], pd.Timestamp("2026-04-01T01:00Z"))
        self.assertEqual(hourly["generation_power"].iloc[0], 1)
        self.assertEqual(hourly["generation_power"].iloc[1], 1)
        self.assertEqual(hourly["valid_samples"].iloc[1], 11)
        self.assertEqual(hourly["generation_power"].iloc[2], 0)
        self.assertEqual(report["complete_hours"], 2)
        self.assertEqual(report["accepted_hours"], 3)
        self.assertEqual(report["partial_hours_accepted"], 1)
        pd.testing.assert_frame_equal(data, before)
        data["generationPower"] = data["generationPower"] / 1000
        hourly_kw, _ = preparation.prepare_generation(data, "kW")
        pd.testing.assert_frame_equal(hourly, hourly_kw)


    def test_duplicates_mixed_stations_and_off_grid_readings_are_rejected(self):
        times = pd.date_range("2026-04-01", periods=12, freq="5min", tz="UTC")
        data = pd.DataFrame({"station_id": "test", "timestamp_utc": times, "generationPower": 1000})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            preparation.prepare_generation(pd.concat([data, data.iloc[:1]]), "W")
        changed = data.copy()
        changed.iloc[0, changed.columns.get_loc("station_id")] = "other"
        with self.assertRaisesRegex(ValueError, "one station"):
            preparation.prepare_generation(changed, "W")
        changed = data.copy()
        changed["timestamp_utc"] += pd.Timedelta(seconds=1)
        with self.assertRaisesRegex(ValueError, "sampling grid"):
            preparation.prepare_generation(changed, "W")


    def test_invalid_power_is_not_a_measured_zero(self):
        times = pd.date_range("2026-04-01", periods=12, freq="5min", tz="UTC")
        data = pd.DataFrame({"station_id": "test", "timestamp_utc": times, "generationPower": 1000.0})
        for value in [-1, np.inf, np.nan]:
            data.iloc[0, data.columns.get_loc("generationPower")] = value
            hourly, report = preparation.prepare_generation(data, "W")
            self.assertEqual(report["complete_hours"], 0)
            self.assertEqual(hourly["valid_samples"].iloc[0], 11)
            # Invalid samples are excluded from the mean, not replaced by zero.
            self.assertEqual(hourly["generation_power"].iloc[0], 1)
        with self.assertRaisesRegex(ValueError, "not inferred"):
            preparation.prepare_generation(data, "unknown")


    def test_coverage_boundary_and_strict_override(self):
        times = pd.date_range("2026-04-01", periods=48, freq="5min", tz="UTC")
        data = pd.DataFrame({"station_id": "test", "timestamp_utc": times, "generationPower": 1200.0})
        # Four hours with 12, 11, 10 and 9 valid samples respectively.
        data.loc[[12, 24, 25, 36, 37, 38], "generationPower"] = np.nan
        before = data.copy(deep=True)
        hourly, report = preparation.prepare_generation(data, "W")
        self.assertEqual(hourly["accepted"].tolist(), [True, True, True, False])
        self.assertEqual(hourly["valid_samples"].tolist(), [12, 11, 10, 9])
        np.testing.assert_allclose(hourly["coverage_fraction"], np.array([12, 11, 10, 9]) / 12)
        np.testing.assert_allclose(hourly["generation_power"].iloc[:3], 1.2)
        self.assertTrue(pd.isna(hourly["generation_power"].iloc[3]))
        self.assertEqual(report["minimum_valid_samples_per_hour"], 10)
        self.assertEqual(report["accepted_hours"], 3)
        self.assertEqual(report["complete_hours"], 1)
        self.assertEqual(report["partial_hours_accepted"], 2)
        self.assertEqual(report["excluded_hours"], 1)
        self.assertEqual(report["excluded_hours_percent"], 25)
        self.assertEqual(report["valid_samples_in_accepted_hours"], 33)
        self.assertEqual(report["raw_rows_not_used_in_accepted_hours"], 15)
        self.assertEqual(report["raw_rows_not_used_percent"], 31.25)
        strict, _ = preparation.prepare_generation(data, "W", minimum_coverage=1.0)
        self.assertEqual(strict["accepted"].tolist(), [True, False, False, False])
        # Missing rows have the same coverage effect as invalid readings.
        absent, _ = preparation.prepare_generation(data.dropna(), "W")
        pd.testing.assert_frame_equal(hourly, absent)
        pd.testing.assert_frame_equal(data, before)


    def test_coverage_scales_with_sampling_interval_and_rejects_invalid_threshold(self):
        times = pd.date_range("2026-04-01", periods=5, freq="10min", tz="UTC")
        data = pd.DataFrame({"station_id": "test", "timestamp_utc": times, "generationPower": 0.0})
        hourly, report = preparation.prepare_generation(data, "native", sample_minutes=10)
        self.assertEqual(report["expected_samples_per_hour"], 6)
        self.assertEqual(report["minimum_valid_samples_per_hour"], 5)
        self.assertEqual(hourly["generation_power"].iloc[0], 0)
        for coverage in [0, -1, 1.1, np.nan, np.inf]:
            with self.subTest(coverage=coverage):
                with self.assertRaisesRegex(ValueError, "minimum_coverage"):
                    preparation.prepare_generation(data, "native", minimum_coverage=coverage)


if __name__ == "__main__":
    unittest.main()
