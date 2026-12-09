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
    "type": "Typ produktu",
    "air_temp_k": "Temperatura powietrza [K]",
    "process_temp_k": "Temperatura procesu [K]",
    "rotational_speed_rpm": "Prędkość obrotowa [obr./min]",
    "torque_nm": "Moment obrotowy [Nm]",
    "tool_wear_min": "Zużycie narzędzia [min]",
}
# Kolumny tabeli historii i ich nagłówki w interfejsie.
HISTORY_COLUMNS = {
    "id": "nr",
    "created_at": "czas",
    "probability": "prawdopodobieństwo",
    "prediction": "awaria",
    "input_json": "dane wejściowe",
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
            errors.append(f"{FIELD_LABELS[name]}: wartość musi być większa od 0")
    # Zerowy moment i zerowe zużycie są możliwe (bieg jałowy, nowe narzędzie).
    for name in ["torque_nm", "tool_wear_min"]:
        if values[name] < 0:
            errors.append(f"{FIELD_LABELS[name]}: wartość nie może być ujemna")
    # Bardzo duże liczby dają nieskończoną moc albo obciążenie, a model nie przyjmuje nieskończoności.
    if not np.isfinite(compute_derived(pd.DataFrame([values])).to_numpy()).all():
        errors.append("Za duże wartości: moc albo obciążenie narzędzia nie jest liczbą skończoną")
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
    st.caption("Przewidywanie awarii maszyny na podstawie parametrów procesu (dane AI4I 2020)")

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
        submitted = st.form_submit_button("Przewiduj")

    if submitted:
        errors = check_input(values)
        for error in errors:
            st.error(error)
        if not errors:
            probability, prediction = predict(model, values)
            database.save_prediction(db_path, values, probability, prediction)
            if prediction:
                st.error(
                    "Przewidywana AWARIA - zatrzymaj proces i skontroluj maszynę "
                    f"(prawdopodobieństwo {probability:.1%})"
                )
            else:
                st.success(f"Nie przewiduje się awarii (prawdopodobieństwo {probability:.1%})")
            st.metric("Prawdopodobieństwo awarii", f"{probability:.1%}", help=f"Próg decyzji {model['threshold']:.3f}")
            derived = compute_derived(pd.DataFrame([values])).iloc[0]
            c1, c2, c3 = st.columns(3)
            c1.metric("Różnica temperatur", f"{derived['temp_diff_k']:.1f} K")
            c2.metric("Moc", f"{derived['power_w']:.0f} W")
            c3.metric("Obciążenie narzędzia", f"{derived['strain_min_nm']:.0f} min*Nm")

    st.subheader("Historia")
    history = database.get_history(db_path)
    if history:
        frame = pd.DataFrame(history)
        # Baza zapisuje czas w UTC, a tabela pokazuje czas lokalny.
        frame["created_at"] = [
            datetime.fromisoformat(t).astimezone().strftime("%Y-%m-%d %H:%M:%S") for t in frame["created_at"]
        ]
        st.dataframe(frame[list(HISTORY_COLUMNS)].rename(columns=HISTORY_COLUMNS), hide_index=True)
    else:
        st.info("Nie ma jeszcze zapisanych predykcji.")


if __name__ == "__main__":
    main()
