"""Predict the shelter's average solar power for each hour with gradient boosting."""

import numpy as np
import pandas as pd
import sklearn.ensemble

import src.predict.data_preparation as preparation


def fit_gradient_boosting(train, power_unit="native", n_estimators=100,
                          learning_rate=0.1, max_depth=3,
                          min_samples_per_leaf=5, random_state=42):
    """Fit a gradient boosted regressor on earlier hours with measured generation and weather."""
    if power_unit not in ("native", "kW"):
        raise ValueError("Use native API units or convert the training power to kW first.")
    if "generation_power" not in train:
        raise ValueError("Training needs a generation_power column.")

    # Reuse the same three weather columns as the linear and random forest models.
    # Sorting first keeps the weather and the measured power in the same order.
    train = train.sort_index()
    weather = preparation.prepare_weather(train)
    observed_power = train["generation_power"].to_numpy(dtype=float)
    if weather.isna().any().any():
        raise ValueError("Training needs complete weather values.")
    if not np.isfinite(observed_power).all() or (observed_power < 0).any():
        raise ValueError("Training power must be finite and non-negative.")
    if not (observed_power > 0).any():
        raise ValueError("No positive solar production in the training period.")

    # Trees are built sequentially, each correcting the residual errors of the
    # previous ensemble. Shallow trees and a moderate learning rate reduce overfitting.
    booster = sklearn.ensemble.GradientBoostingRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        min_samples_leaf=min_samples_per_leaf,
        random_state=random_state,
    )
    booster.fit(weather, observed_power)

    return {
        "booster": booster,
        "feature_names": weather.columns.tolist(),
        "power_unit": power_unit,
    }


def predict_gradient_boosting(weather, model):
    """Return one prediction for each hourly weather row."""
    weather = preparation.prepare_weather(weather)
    if weather.isna().any().any():
        raise ValueError("Forecast weather contains missing or invalid values.")
    if weather.columns.tolist() != model["feature_names"]:
        raise ValueError("Forecast features do not match the fitted model.")

    raw_power = model["booster"].predict(weather)
    # Gradient boosting can output small negative values near zero generation;
    # clip to zero and enforce zero power when there is no sunlight.
    generation_power = np.maximum(raw_power, 0)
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
