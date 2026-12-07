"""Streamlit interface. Run with: streamlit run app.py"""

from datetime import datetime

import pandas as pd
import streamlit as st

import database
from ml.predictor import FIELD_LABELS, check_input, load_model, predict

st.set_page_config(page_title="Praemonitus", layout="centered")


@st.cache_resource
def get_model():
    """Load the model once per server process; Streamlit re-runs this script on every click."""
    return load_model()


model, card = get_model()
ranges = card["training_ranges"]
# Read on every run of the script, so the tests can use a temporary database.
db_path = database.DEFAULT_DB_PATH

st.title("Praemonitus")
st.caption("Machine failure prediction from process parameters (AI4I 2020 data)")

with st.form("prediction"):
    raw = {"type": st.selectbox(FIELD_LABELS["type"], ["L", "M", "H"], index=1, key="type")}
    cols = st.columns(2)
    defaults = {
        "air_temp_k": 300.0,
        "process_temp_k": 310.0,
        "rotational_speed_rpm": 1500.0,
        "torque_nm": 40.0,
        "tool_wear_min": 100.0,
    }
    for i, name in enumerate(defaults):
        bounds = ranges[name]
        raw[name] = cols[i % 2].number_input(
            FIELD_LABELS[name],
            value=defaults[name],
            step=0.1 if "temp" in name else 1.0,
            format="%.1f",
            help=f"Training range: {bounds['min']:g} - {bounds['max']:g}",
            key=name,
        )
    submitted = st.form_submit_button("Predict")

if submitted:
    values, errors = check_input(raw)
    if errors:
        for error in errors:
            st.error(error)
    else:
        result = predict(model, card, values)
        database.save_prediction(db_path, result, "streamlit")
        probability = result["probability"]
        if result["prediction"]:
            st.error(f"FAILURE expected - stop the process and inspect the machine "
                     f"(probability {probability:.1%})")
        else:
            st.success(f"No failure expected (probability {probability:.1%})")
        st.metric("Failure probability", f"{probability:.1%}",
                  help=f"Decision threshold {result['threshold']:.3f}")
        derived = result["derived"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Temperature difference", f"{derived['temp_diff_k']:.1f} K")
        c2.metric("Power", f"{derived['power_w']:.0f} W")
        c3.metric("Tool strain", f"{derived['strain_min_nm']:.0f} min*Nm")
        if result["out_of_range_fields"]:
            labels = ", ".join(FIELD_LABELS[name] for name in result["out_of_range_fields"])
            st.warning(f"Outside the training data range: {labels}. The prediction is less reliable.")

st.subheader("History")
only = st.radio("Show", ["all", "failures", "no failures"], horizontal=True, key="filter")
filter_value = {"all": None, "failures": 1, "no failures": 0}[only]
history = database.get_history(db_path, 50, prediction=filter_value)
if history:
    frame = pd.DataFrame(history)
    frame["created_at"] = [
        datetime.fromisoformat(t).astimezone().strftime("%Y-%m-%d %H:%M:%S")
        for t in frame["created_at"]
    ]
    st.dataframe(
        frame[["id", "created_at", "source", "probability", "prediction", "out_of_range", "input_json"]],
        hide_index=True,
    )
else:
    st.info("No predictions yet.")
st.download_button(
    "Export history to CSV",
    database.history_csv_text(db_path),
    file_name="predictions.csv",
    mime="text/csv",
)

with st.expander("Model information"):
    st.write(f"**Model:** {card['model']} ({card['feature_set']} features)")
    st.write(f"**Model id:** `{card['model_id']}`, trained {card['trained_at']}")
    st.write(f"**Threshold:** {card['threshold']:.3f} (cost of a missed failure : false alarm "
             f"= {card['cost_ratio_fn_fp']}:1)")
    test = card["test_metrics"]
    st.write(
        f"**Test set:** PR-AUC {test['pr_auc']:.3f}, recall {test['recall']:.3f}, "
        f"precision {test['precision']:.3f}, {test['fp_per_1000']:.1f} false alarms per 1000 runs"
    )
