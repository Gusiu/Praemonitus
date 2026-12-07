"""Prediction for the Streamlit app and the console: checking the input, loading the model
and predicting one run.

Impossible values (a negative tool wear, a temperature of 0 K, text instead of a number) are
rejected with a readable message. Values outside the range seen in training are allowed,
but they are flagged, because the prediction is less reliable there.
"""

import json
import math
import time
from pathlib import Path

import joblib
import pandas as pd

from ml.data import CARD_PATH, INPUT_FEATURES, MODEL_PATH, PRODUCT_TYPES, compute_derived, sha256_file

FIELD_LABELS = {
    "type": "Product type",
    "air_temp_k": "Air temperature [K]",
    "process_temp_k": "Process temperature [K]",
    "rotational_speed_rpm": "Rotational speed [rpm]",
    "torque_nm": "Torque [Nm]",
    "tool_wear_min": "Tool wear [min]",
}
# Torque and tool wear can be 0; temperatures and rotational speed must be above 0.
CAN_BE_ZERO = ["torque_nm", "tool_wear_min"]


def check_field(name, value):
    """Check and convert one input value; numbers may come as text (console, CSV).

    Returns (value, None) for a valid value and (None, error message) otherwise.
    """
    label = FIELD_LABELS[name]
    if name == "type":
        product_type = str(value).strip().upper()
        if product_type not in PRODUCT_TYPES:
            return None, f"{label}: must be L, M or H"
        return product_type, None

    try:
        number = float(value)
    except (TypeError, ValueError):
        return None, f"{label}: must be a number"
    if not math.isfinite(number):
        return None, f"{label}: must be a finite number"
    if name in CAN_BE_ZERO and number < 0:
        return None, f"{label}: must be 0 or more"
    if name not in CAN_BE_ZERO and number <= 0:
        return None, f"{label}: must be greater than 0"
    return number, None


def check_input(raw):
    """Check all six inputs. Returns (values, errors); the input is valid when errors is empty."""
    values = {}
    errors = []
    for name, label in FIELD_LABELS.items():
        if name not in raw:
            errors.append(f"{label}: missing")
            continue
        value, error = check_field(name, raw[name])
        if error:
            errors.append(error)
        else:
            values[name] = value
    errors += [f"{name}: unknown field" for name in raw if name not in FIELD_LABELS]
    return values, errors


def out_of_range_fields(values, ranges):
    """Names of the inputs outside the [min, max] range seen in training."""
    return [
        name for name, bounds in ranges.items()
        if not bounds["min"] <= values[name] <= bounds["max"]
    ]


def load_model(model_path=MODEL_PATH, card_path=CARD_PATH):
    """Load the model card and the model. Returns (model, card).

    A joblib file is a pickle and can run code when it is loaded, so the SHA-256 of the
    file is compared with the one in the card first.
    """
    card = json.loads(Path(card_path).read_text(encoding="utf-8"))
    actual = sha256_file(model_path)
    if actual != card["model_sha256"]:
        raise ValueError(
            f"SHA-256 of {model_path} ({actual}) does not match the model card "
            f"({card['model_sha256']}); refusing to load."
        )
    return joblib.load(model_path), card


def predict(model, card, values):
    """Predict one run from checked input values (the result of check_input)."""
    start = time.perf_counter()
    frame = pd.DataFrame([values])[INPUT_FEATURES]
    probability = float(model.predict_proba(frame)[0, 1])
    latency_ms = (time.perf_counter() - start) * 1000

    threshold = card["threshold"]
    derived = compute_derived(frame).iloc[0]
    return {
        "inputs": values,
        "probability": probability,
        "threshold": threshold,
        "prediction": int(probability >= threshold),
        "out_of_range_fields": out_of_range_fields(values, card["training_ranges"]),
        "derived": {name: float(value) for name, value in derived.items()},
        "model_id": card["model_id"],
        "latency_ms": latency_ms,
    }
