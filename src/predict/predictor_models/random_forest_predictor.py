"""Predict the shelter's average solar power for each hour with a random forest."""

import numpy as np
import pandas as pd
import sklearn.ensemble

import src.predict.data_preparation as preparation


def fit_random_forest(train, power_unit="native", n_trees=100,
                      min_samples_per_leaf=5, random_state=42):
    """Fit the forest on earlier hours with measured generation and weather."""
    if power_unit not in ("native", "kW"):
        raise ValueError("Use native API units or convert the training power to kW first.")
    if "generation_power" not in train:
        raise ValueError("Training needs a generation_power column.")

    # Reuse the same three weather columns as the linear model. Sorting first
    # keeps the weather and the measured power in the same order.
    train = train.sort_index()
    weather = preparation.prepare_weather(train)
    observed_power = train["generation_power"].to_numpy(dtype=float)
    if weather.isna().any().any():
        raise ValueError("Training needs complete weather values.")
    if not np.isfinite(observed_power).all() or (observed_power < 0).any():
        raise ValueError("Training power must be finite and non-negative.")
    if not (observed_power > 0).any():
        raise ValueError("No positive solar production in the training period.")

    # Each tree sees a random sample of the training hours, with some hours
    # possibly drawn more than once. It also tries a random subset of the
    # weather columns at each split. The seed lets us repeat the same run.
    #
    # A leaf is the group of hours at the end of a branch. Requiring a few
    # samples in each leaf helps stop a tree from memorising individual hours.
    features_per_split = "sqrt"
    forest = sklearn.ensemble.RandomForestRegressor(
        n_estimators=n_trees,
        min_samples_leaf=min_samples_per_leaf,
        max_features=features_per_split,
        random_state=random_state,
    )
    forest.fit(weather, observed_power)

    return {
        "forest": forest,
        "feature_names": weather.columns.tolist(),
        "power_unit": power_unit,
    }


def predict_random_forest(weather, model):
    """Return one prediction for each hourly weather row."""
    weather = preparation.prepare_weather(weather)
    if weather.isna().any().any():
        raise ValueError("Forecast weather contains missing or invalid values.")
    if weather.columns.tolist() != model["feature_names"]:
        raise ValueError("Forecast features do not match the fitted model.")

    # Each tree makes an estimate for the hour. predict() gives their average.
    raw_power = model["forest"].predict(weather)
    generation_power = raw_power.copy()

    # Use the same zero-radiation rule as the linear model, so both forecasts
    # give zero power for hours where the weather reports no sunlight.
    no_radiation = weather["shortwave_radiation"].to_numpy() == 0
    generation_power[no_radiation] = 0
    predictions = pd.DataFrame({
        "raw_generation_power": raw_power,
        "generation_power": generation_power,
    }, index=weather.index)

    # Average power (kW) times the interval length (hours) gives energy (kWh).
    # Only do this when the training data was already in kW.
    if model["power_unit"] == "kW":
        interval_hours = 1
        predictions["generation_kw"] = generation_power
        predictions["generation_kwh"] = generation_power * interval_hours
    return predictions
