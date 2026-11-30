"""Check the prediction/scheduling boundary without inventing consumption."""

import unittest

import numpy as np
import pandas as pd

from src.predict.scheduling_forecast import to_scheduler_forecast


class SchedulingForecastTests(unittest.TestCase):
    def setUp(self):
        self.times = pd.date_range("2026-06-14T20:00Z", periods=30, freq="h")
        self.predictions = pd.DataFrame({"generation_kw": np.arange(30)}, index=self.times)
        self.weather = pd.DataFrame({"cloud_cover": 20.0}, index=self.times)
        self.base = pd.DataFrame({"base_load_kw": 0.3}, index=self.times)
        self.day = "2026-06-15"

    def test_local_day_alignment_and_input_preservation(self):
        before = self.predictions.copy(deep=True)
        result = to_scheduler_forecast(
            self.predictions.iloc[::-1], self.weather, self.base, self.day,
        )
        self.assertEqual(result.columns.tolist(), ["hour", "cloud_cover_pct", "pv_kw", "base_load_kw"])
        self.assertEqual(result.hour.tolist(), list(range(24)))
        # Summer midnight is 22:00 UTC; the first interval ends at 23:00 UTC.
        self.assertEqual(result.pv_kw.tolist(), list(range(3, 27)))
        np.testing.assert_array_equal(result.base_load_kw, 0.3)
        pd.testing.assert_frame_equal(self.predictions, before)

    def test_native_units_missing_hours_and_non_hourly_data_are_rejected(self):
        for data in [
            self.predictions.rename(columns={"generation_kw": "generation_power"}),
            self.predictions.drop(self.times[5]),
            self.predictions.set_axis(self.times + pd.Timedelta(minutes=15)),
            pd.concat([self.predictions, self.predictions.iloc[[5]]]),
            self.predictions.set_axis(self.times.tz_localize(None)),
        ]:
            with self.subTest(columns=data.columns.tolist()), self.assertRaises(ValueError):
                to_scheduler_forecast(data, self.weather, self.base, self.day)

    def test_invalid_consumption_cloud_cover_and_dst_days_are_rejected(self):
        for value in [-1, np.nan, np.inf]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                to_scheduler_forecast(
                    self.predictions, self.weather, self.base.assign(base_load_kw=value), self.day,
                )
        with self.assertRaisesRegex(ValueError, "100"):
            to_scheduler_forecast(
                self.predictions, self.weather.assign(cloud_cover=101), self.base, self.day,
            )
        for day in ["2026-03-29", "2026-10-25"]:
            with self.subTest(day=day), self.assertRaisesRegex(ValueError, "daylight-saving"):
                to_scheduler_forecast(self.predictions, self.weather, self.base, day)


if __name__ == "__main__":
    unittest.main()
