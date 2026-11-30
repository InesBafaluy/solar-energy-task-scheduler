"""Check pvlib's shared predictor interface using synthetic weather only."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pvlib

import config
import src.predict.predictor_models.pvlib_predictor as predictor
import src.predict.predictors_comparator as comparator


def example_weather(minutes=60):
    # Include the change to summer time to catch one-hour alignment mistakes.
    times = pd.date_range("2026-03-28", periods=48 * 60 // minutes,
                          freq=f"{minutes}min", tz="Europe/Andorra", name="time")
    location = pvlib.location.Location(config.LATITUDE, config.LONGITUDE,
                                       altitude=config.ALTITUDE_M)
    weather = location.get_clearsky(times - pd.Timedelta(minutes=minutes / 2))
    weather.index = times
    weather["temp_air"] = -3.0
    weather["wind_speed"] = 2.0
    return weather


class PvlibTests(unittest.TestCase):
    def test_names_units_utc_and_input_preservation(self):
        names = {"ghi": "shortwave_radiation", "dni": "direct_normal_irradiance",
                 "dhi": "diffuse_radiation", "temp_air": "temperature_2m",
                 "wind_speed": "wind_speed_10m"}
        for minutes in [15, 60]:
            with self.subTest(minutes=minutes):
                weather = example_weather(minutes).iloc[::-1]
                before = weather.copy(deep=True)
                standard = weather.rename(columns=names)
                standard_before = standard.copy(deep=True)
                predictions = predictor.predict_pvlib(standard, minutes)
                pd.testing.assert_frame_equal(predictions, predictor.predict_pvlib(weather, minutes))
                pd.testing.assert_frame_equal(weather, before)
                pd.testing.assert_frame_equal(standard, standard_before)
                pd.testing.assert_index_equal(predictions.index, before.sort_index().index.tz_convert("UTC"))
                np.testing.assert_array_equal(predictions.generation_power, predictions.generation_kw)
                np.testing.assert_allclose(predictions.generation_kwh, predictions.generation_kw * (minutes / 60))
                night = weather.sort_index().ghi == 0
                self.assertTrue((predictions.loc[night, "generation_power"] == 0).all())
                np.testing.assert_array_equal(predictions.loc[night, "inverter_standby_kwh"], 0)
                self.assertTrue((predictions.generation_power > 0).any())
                np.testing.assert_allclose(predictions.inverter_standby_kwh,
                                           -predictions.raw_generation_power.clip(upper=0) * (minutes / 60))


    def test_capacity_and_inverter_limits_follow_config(self):
        weather = example_weather()
        with patch.object(config, "INSTALLED_CAPACITY_KWP", 1.0):
            small = predictor.predict_pvlib(weather)
        full = predictor.predict_pvlib(weather)
        self.assertGreater(full.generation_kw.max(), small.generation_kw.max() * 10)
        self.assertAlmostEqual(full.generation_kw.max(), config.INVERTER_AC_LIMIT_KW)
        self.assertTrue((full.generation_kw <= config.INVERTER_AC_LIMIT_KW).all())
        with patch.object(config, "INVERTER_AC_LIMIT_KW", 3.0):
            with patch.object(config, "NUMBER_OF_INVERTERS", 2):
                two = predictor.predict_pvlib(weather)
        self.assertAlmostEqual(two.generation_kw.max(), 6.0)

    def test_array_capacity_is_not_multiplied_by_inverter_count(self):
        weather = example_weather()
        with patch.object(config, "INSTALLED_CAPACITY_KWP", 2.0):
            with patch.object(config, "INVERTER_AC_LIMIT_KW", 2.0):
                one = predictor.predict_pvlib(weather)
                with patch.object(config, "NUMBER_OF_INVERTERS", 2):
                    two = predictor.predict_pvlib(weather)
        self.assertLess(two.generation_kw.max(), one.generation_kw.max() * 1.1)

    def test_explicit_standby_and_invalid_capacity_settings(self):
        weather = example_weather()
        with patch.object(config, "INVERTER_STANDBY_W", 10):
            with patch.object(config, "NUMBER_OF_INVERTERS", 2):
                result = predictor.predict_pvlib(weather)
        night = weather.ghi == 0
        np.testing.assert_allclose(result.loc[night, "inverter_standby_kwh"], 0.02)
        np.testing.assert_array_equal(result.loc[night, "generation_kw"], 0)
        for setting, value in [
            ("INSTALLED_CAPACITY_KWP", 0), ("INSTALLED_CAPACITY_KWP", np.nan),
            ("INVERTER_AC_LIMIT_KW", -1), ("NUMBER_OF_INVERTERS", 1.5),
            ("INVERTER_NOMINAL_EFFICIENCY", 0), ("INVERTER_NOMINAL_EFFICIENCY", 1.1),
            ("INVERTER_STANDBY_W", -1),
        ]:
            with self.subTest(setting=setting, value=value), patch.object(config, setting, value):
                with self.assertRaisesRegex(ValueError, setting):
                    predictor.predict_pvlib(weather)

    def test_invalid_weather_and_numeric_text(self):
        weather = example_weather()
        np.testing.assert_allclose(predictor.predict_pvlib(weather.astype(str)),
                                   predictor.predict_pvlib(weather), rtol=1e-12)
        for column, value in [("ghi", -1), ("dni", np.inf), ("dhi", np.nan),
                              ("wind_speed", -1), ("temp_air", "bad"),
                              ("pressure", 0), ("pressure", np.inf)]:
            with self.subTest(column=column, value=value):
                with self.assertRaises(ValueError):
                    predictor.predict_pvlib(weather.assign(**{column: value}))
        off_grid = weather.set_axis(weather.index + pd.Timedelta(minutes=5))
        with self.assertRaisesRegex(ValueError, "match the interval"):
            predictor.predict_pvlib(off_grid)
        missing_time = weather.copy()
        missing_time.index = pd.DatetimeIndex([pd.NaT, *weather.index[1:]])
        with self.assertRaisesRegex(ValueError, "timestamps"):
            predictor.predict_pvlib(missing_time)

    def test_geometry_uses_midpoints_and_keeps_output_at_interval_ends(self):
        weather = example_weather()
        with patch.object(pvlib.solarposition, "get_solarposition",
                          wraps=pvlib.solarposition.get_solarposition) as solar_position:
            predictions = predictor.predict_pvlib(weather)
        expected = weather.index.tz_convert("UTC") - pd.Timedelta(minutes=30)
        pd.testing.assert_index_equal(solar_position.call_args.kwargs["time"], expected)
        pd.testing.assert_index_equal(predictions.index, weather.index.tz_convert("UTC"))

    def test_real_comparator_integration(self):
        times = pd.date_range("2026-03-20T01:00Z", periods=14 * 24, freq="1h", name="time")
        radiation = np.maximum(0, np.sin((times.hour.to_numpy() - 6) * np.pi / 12)) * 800
        weather = pd.DataFrame({
            "shortwave_radiation": radiation, "direct_normal_irradiance": radiation,
            "diffuse_radiation": 0.0, "temperature_2m": 5.0,
            "wind_speed_10m": 2.0, "pressure": 75000.0,
        }, index=times)
        hourly = pd.DataFrame({"generation_power": radiation * 0.005}, index=times)
        summary, predictions, details = comparator.compare_predictors(hourly, weather, power_unit="kW")
        row = summary.set_index("model").loc["pvlib"]
        self.assertIn("example equipment", row["status"])
        self.assertEqual(row["observations"], details["testing_rows"])
        expected = predictor.predict_pvlib(weather.loc[predictions.index])
        np.testing.assert_array_equal(predictions.pvlib, expected.generation_power)


if __name__ == "__main__":
    unittest.main()
