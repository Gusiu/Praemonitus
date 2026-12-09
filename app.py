"""Aplikacja Streamlit: prognoza awarii maszyny z parametrów przebiegu.

Uruchomienie: streamlit run app.py
"""

from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import database
from features import PRODUCT_TYPES, compute_derived

# Model zapisany przez notebook: słownik z potokiem ("pipeline") i progiem decyzji ("threshold").
MODEL_PATH = Path(__file__).parent / "models" / "model.joblib"
FIELD_LABELS = {
    "type": "Product type",
    "air_temp_k": "Air temperature [K]",
    "process_temp_k": "Process temperature [K]",
    "rotational_speed_rpm": "Rotational speed [rpm]",
    "torque_nm": "Torque [Nm]",
    "tool_wear_min": "Tool wear [min]",
}
# Wartości początkowe formularza: typowy przebieg bez awarii.
DEFAULTS = {
    "air_temp_k": 300.0,
    "process_temp_k": 310.0,
    "rotational_speed_rpm": 1500.0,
    "torque_nm": 40.0,
    "tool_wear_min": 100.0,
}


def check_input(values):
    """Błędy dla wartości, które fizycznie nie mogą wystąpić; pusta lista, gdy dane są poprawne."""
    errors = []
    for name in ["air_temp_k", "process_temp_k", "rotational_speed_rpm"]:
        if values[name] <= 0:
            errors.append(f"{FIELD_LABELS[name]}: must be greater than 0")
    # Zerowy moment i zerowe zużycie są możliwe (bieg jałowy, nowe narzędzie).
    for name in ["torque_nm", "tool_wear_min"]:
        if values[name] < 0:
            errors.append(f"{FIELD_LABELS[name]}: must be 0 or more")
    # Bardzo duże liczby dają nieskończoną moc albo obciążenie, a model nie przyjmuje nieskończoności.
    if not np.isfinite(compute_derived(pd.DataFrame([values])).to_numpy()).all():
        errors.append("Values too large: power or tool strain is not a finite number")
    return errors


def predict(model, values):
    """Prawdopodobieństwo awarii i decyzja (1 - awaria, 0 - brak awarii) dla jednego przebiegu."""
    frame = pd.DataFrame([values])
    probability = float(model["pipeline"].predict_proba(frame)[0, 1])
    return probability, int(probability >= model["threshold"])


@st.cache_resource
def load_model():
    """Model wczytany raz na proces serwera, bo Streamlit wykonuje skrypt od nowa po każdym kliknięciu."""
    return joblib.load(MODEL_PATH)


def main():
    st.set_page_config(page_title="Praemonitus", layout="centered")
    model = load_model()
    # Ścieżka czytana przy każdym wykonaniu skryptu, więc testy mogą podstawić tymczasową bazę.
    db_path = database.DEFAULT_DB_PATH

    st.title("Praemonitus")
    st.caption("Machine failure prediction from process parameters (AI4I 2020 data)")

    with st.form("prediction"):
        values = {"type": st.selectbox(FIELD_LABELS["type"], PRODUCT_TYPES, index=1, key="type")}
        columns = st.columns(2)
        for i, (name, default) in enumerate(DEFAULTS.items()):
            values[name] = columns[i % 2].number_input(
                FIELD_LABELS[name],
                value=default,
                step=0.1 if "temp" in name else 1.0,
                format="%.1f",
                key=name,
            )
        submitted = st.form_submit_button("Predict")

    if submitted:
        errors = check_input(values)
        for error in errors:
            st.error(error)
        if not errors:
            probability, prediction = predict(model, values)
            database.save_prediction(db_path, values, probability, prediction)
            if prediction:
                st.error(
                    f"FAILURE expected - stop the process and inspect the machine (probability {probability:.1%})"
                )
            else:
                st.success(f"No failure expected (probability {probability:.1%})")
            st.metric("Failure probability", f"{probability:.1%}", help=f"Decision threshold {model['threshold']:.3f}")
            derived = compute_derived(pd.DataFrame([values])).iloc[0]
            c1, c2, c3 = st.columns(3)
            c1.metric("Temperature difference", f"{derived['temp_diff_k']:.1f} K")
            c2.metric("Power", f"{derived['power_w']:.0f} W")
            c3.metric("Tool strain", f"{derived['strain_min_nm']:.0f} min*Nm")

    st.subheader("History")
    history = database.get_history(db_path)
    if history:
        frame = pd.DataFrame(history)
        # Baza zapisuje czas w UTC, a tabela pokazuje czas lokalny.
        frame["created_at"] = [
            datetime.fromisoformat(t).astimezone().strftime("%Y-%m-%d %H:%M:%S") for t in frame["created_at"]
        ]
        st.dataframe(frame[["id", "created_at", "probability", "prediction", "input_json"]], hide_index=True)
    else:
        st.info("No predictions yet.")


if __name__ == "__main__":
    main()
