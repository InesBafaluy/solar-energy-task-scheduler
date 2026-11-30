"""Check hourly alignment, incremental updates and preservation after failures."""

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import requests

import config
import src.collect_data.update_weather as updater


def example_weather(days, variables):
    frames = []
    for day in days:
        hours = pd.date_range(day, periods=24, freq="1h", tz="UTC", name="time")
        frames.append(pd.DataFrame(1.0, index=hours, columns=variables))
    return pd.concat(frames)


class WeatherCsvTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.energy = self.root / "energy.csv"
        self.weather = self.root / "weather.csv"
        self.output = redirect_stdout(io.StringIO())
        self.output.__enter__()
        self.download = patch.object(updater, "get_weather_history", side_effect=example_weather)
        self.mock_download = self.download.start()

    def tearDown(self):
        self.download.stop()
        self.output.__exit__(None, None, None)
        self.directory.cleanup()

    def save_energy(self, times):
        pd.DataFrame({"timestamp_utc": times}).to_csv(self.energy, index=False)

    def update(self):
        return updater.update_weather_csv(self.energy)

    def test_create_matches_interval_ends_including_next_midnight(self):
        self.save_energy(["2025-01-21T23:00:00+00:00", "2025-01-21T23:55:00+00:00"])
        result = self.update()
        self.assertEqual(list(result.index), [pd.Timestamp("2025-01-22T00:00:00Z")])
        self.assertEqual(self.mock_download.call_args.kwargs["days"], ["2025-01-22"])
        saved = pd.read_csv(self.weather)
        self.assertTrue(saved["time"].str.endswith("+00:00").all())
        self.assertEqual(saved.columns.tolist(), ["time"] + config.WEATHER_VARIABLES)
        metadata = json.loads(self.weather.with_suffix(".metadata.json").read_text())
        self.assertEqual(metadata["missing_weather_hours"], 0)
        self.assertEqual(metadata["latitude"], config.LATITUDE)

    def test_unchanged_cache_needs_no_download_and_new_hours_are_appended(self):
        self.save_energy(["2025-01-21T10:00:00Z"])
        self.update()
        self.mock_download.reset_mock()
        self.update()
        self.mock_download.assert_not_called()
        self.save_energy(["2025-01-21T10:00:00Z", "2025-01-22T12:00:00Z"])
        result = self.update()
        self.assertEqual(len(result), 27)
        self.assertTrue(result.index.is_unique)
        self.assertFalse(result.isna().any().any())

    def test_missing_old_hour_and_backfilled_earlier_day_are_retried(self):
        self.save_energy(["2025-01-22T00:00:00Z", "2025-01-22T03:00:00Z"])
        self.update()
        saved = pd.read_csv(self.weather)
        saved.loc[1, "shortwave_radiation"] = np.nan
        saved.to_csv(self.weather, index=False)
        self.save_energy(["2025-01-21T23:00:00Z", "2025-01-22T03:00:00Z"])
        result = self.update()
        self.assertFalse(result.isna().any().any())
        self.assertEqual(result.index.min(), pd.Timestamp("2025-01-22T00:00:00Z"))

    def test_network_failure_preserves_saved_weather_and_energy(self):
        self.save_energy(["2025-01-21T10:00:00Z"])
        self.update()
        weather_before = self.weather.read_bytes()
        self.save_energy(["2025-01-21T10:00:00Z", "2025-01-22T12:00:00Z"])
        energy_before = self.energy.read_bytes()
        self.mock_download.side_effect = requests.ConnectionError("offline")
        with self.assertRaises(requests.ConnectionError):
            self.update()
        self.assertEqual(self.weather.read_bytes(), weather_before)
        self.assertEqual(self.energy.read_bytes(), energy_before)

    def test_month_checkpoint_survives_a_later_request_failure(self):
        self.save_energy(["2025-01-31T22:00:00Z", "2025-02-01T01:00:00Z"])
        first = example_weather(["2025-01-31"], config.WEATHER_VARIABLES)
        self.mock_download.side_effect = [first, requests.ConnectionError("offline")]
        with self.assertRaises(requests.ConnectionError):
            self.update()
        saved = pd.read_csv(self.weather)
        self.assertEqual(saved.loc[0, "shortwave_radiation"], 1)
        self.mock_download.side_effect = example_weather
        result = self.update()
        self.assertFalse(result.isna().any().any())

    def test_empty_energy_creates_headers_without_network(self):
        self.save_energy([])
        self.assertTrue(self.update().empty)
        self.mock_download.assert_not_called()
        self.assertEqual(pd.read_csv(self.weather).columns.tolist(),
                         ["time"] + config.WEATHER_VARIABLES)

    def test_location_change_is_rejected_without_overwriting_cache(self):
        self.save_energy(["2025-01-21T10:00:00Z"])
        self.update()
        before = self.weather.read_bytes()
        with patch.object(config, "LATITUDE", config.LATITUDE + 1):
            with self.assertRaisesRegex(ValueError, "location"):
                self.update()
        self.assertEqual(self.weather.read_bytes(), before)

    def test_recent_hours_are_refreshed_without_erasing_saved_values(self):
        hour = pd.Timestamp.now(tz="UTC").floor("1h") - pd.Timedelta(hours=2)
        self.save_energy([hour.isoformat()])
        self.update()
        self.mock_download.reset_mock()
        fresh = example_weather([hour.date().isoformat()], config.WEATHER_VARIABLES)
        fresh["temperature_2m"] = np.nan
        self.mock_download.side_effect = None
        self.mock_download.return_value = fresh
        result = self.update()
        self.mock_download.assert_called_once()
        self.assertEqual(result.iloc[0]["temperature_2m"], 1)


if __name__ == "__main__":
    unittest.main()
