"""Predict the shelter's average solar power for each hour from the weather."""

import numpy as np
import pandas as pd

import src.predict.data_preparation as preparation


def fit_linear(train, power_unit="native"):
    """Find weights minimizing the sum of squared training errors.

    The model learns a starting value and one weight for each weather column.
    """
    if power_unit not in ("native", "kW"):
        raise ValueError("Use native API units or convert the training power to kW first.")
    # Keep the weather rows and measured power in the same order.
    train = train.sort_index().copy()
    features = preparation.prepare_weather(train)
    if features.isna().any().any() or "generation_power" not in train:
        raise ValueError("Training needs complete weather and generation_power.")
    observed_power = train["generation_power"].to_numpy(dtype=float)
    if not np.isfinite(observed_power).all() or (observed_power < 0).any():
        raise ValueError("Training power must be finite and non-negative.")
    if not (observed_power > 0).any():
        raise ValueError("No positive solar production in the training period.")
    # Each row is one hour. The first column is all ones so the model can
    # learn a constant offset, even when the three weather inputs are zero.
    feature_values = features.to_numpy(dtype=float)
    design_matrix = np.column_stack([np.ones(len(train)), feature_values])
    if len(train) <= design_matrix.shape[1]:
        raise ValueError("Need more training observations than regression coefficients.")
    # Least squares picks the weights with the smallest sum of squared errors.
    # weights[0] is the intercept, and weights[1:] are the weather weights.
    weights, residuals, rank, singular_values = np.linalg.lstsq(
        design_matrix, observed_power, rcond=None
    )
    return {
        "method": "ordinary_least_squares_numpy",
        "power_unit": power_unit,
        "feature_names": features.columns.tolist(),
        "intercept": float(weights[0]),
        "coefficients": weights[1:].tolist(),
        "matrix_rank": int(rank),
        "training_rows": len(train),
        "training_mean": float(observed_power.mean()),
    }


def predict_linear(weather, model):
    """Apply learned weights, then enforce non-negative generation and night zero."""
    features = preparation.prepare_weather(weather)
    if features.isna().any().any():
        raise ValueError("Forecast weather contains missing or invalid values.")
    if features.columns.tolist() != model["feature_names"]:
        raise ValueError("Forecast features do not match the fitted model.")
    # For each hour, multiply the weather values by their weights, add them
    # together with @, then add the intercept.
    weights = np.asarray(model["coefficients"], dtype=float)
    raw_power = model["intercept"] + features.to_numpy(dtype=float) @ weights
    # The equation can give negative power or predict power at night.
    # Adjust those cases and keep the raw values so we can compare them.
    generation_power = np.maximum(raw_power, 0)
    no_radiation = features["shortwave_radiation"].to_numpy() == 0
    generation_power[no_radiation] = 0
    results = pd.DataFrame({
        "raw_generation_power": raw_power,
        "generation_power": generation_power,
    }, index=features.index)
    if model["power_unit"] == "kW":
        # Energy is only converted once physical units have been confirmed.
        interval_hours = 1
        results["generation_kw"] = generation_power
        results["generation_kwh"] = generation_power * interval_hours
    return results
