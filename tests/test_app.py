"""Testy aplikacji: sprawdzanie danych, zapisany model, baza danych i interfejs Streamlit."""

import json
from contextlib import closing
from pathlib import Path

import joblib
import pytest
from streamlit.testing.v1 import AppTest

import app
import database

APP = str(Path(__file__).resolve().parent.parent / "app.py")
# Poprawny przebieg: wartości początkowe formularza.
VALID = {"type": "M", **app.DEFAULTS}


def test_valid_input_has_no_errors():
    assert app.check_input(VALID) == []
    assert app.check_input({**VALID, "torque_nm": 0.0, "tool_wear_min": 0.0}) == []


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("air_temp_k", 0.0, "Air temperature [K]: must be greater than 0"),
        ("process_temp_k", -1.0, "Process temperature [K]: must be greater than 0"),
        ("rotational_speed_rpm", 0.0, "Rotational speed [rpm]: must be greater than 0"),
        ("torque_nm", -0.1, "Torque [Nm]: must be 0 or more"),
        ("tool_wear_min", -5.0, "Tool wear [min]: must be 0 or more"),
    ],
)
def test_impossible_value_is_rejected(name, value, message):
    assert app.check_input({**VALID, name: value}) == [message]


def test_saved_model_predicts_known_runs():
    model = joblib.load(app.MODEL_PATH)
    assert 0 < model["threshold"] < 1
    # 15 Nm przy 1400 rpm to moc ok. 2200 W, poniżej granicy awarii zasilania (3500 W).
    probability, prediction = app.predict(model, {**VALID, "rotational_speed_rpm": 1400.0, "torque_nm": 15.0})
    assert prediction == 1 and probability >= model["threshold"]
    probability, prediction = app.predict(model, VALID)
    assert prediction == 0 and probability < model["threshold"]


def test_save_and_history(tmp_path):
    db = tmp_path / "test.db"
    first = database.save_prediction(db, {"type": "M", "torque_nm": 40.0}, 0.01, 0)
    second = database.save_prediction(db, {"type": "L", "torque_nm": 15.0}, 0.9, 1)
    history = database.get_history(db, 10)
    assert [row["id"] for row in history] == [second, first]
    assert history[0]["created_at"].endswith("+00:00")
    assert history[0]["probability"] == 0.9 and history[0]["prediction"] == 1
    assert json.loads(history[1]["input_json"]) == {"torque_nm": 40.0, "type": "M"}
    assert len(database.get_history(db, 1)) == 1


def test_sql_injection_is_stored_as_text(tmp_path):
    db = tmp_path / "test.db"
    payload = "M'); DROP TABLE predictions; --"
    database.save_prediction(db, {"type": payload}, 0.01, 0)
    database.save_prediction(db, {"type": "M"}, 0.01, 0)
    history = database.get_history(db, 10)
    assert len(history) == 2
    assert json.loads(history[1]["input_json"])["type"] == payload


def test_only_time_input_and_result_are_stored(tmp_path):
    with closing(database.connect(tmp_path / "test.db")) as conn:
        columns = [row["name"] for row in conn.execute("PRAGMA table_info(predictions)")]
    assert columns == ["id", "created_at", "input_json", "probability", "prediction"]


@pytest.fixture
def ui(tmp_path, monkeypatch):
    """Aplikacja uruchomiona w AppTest z tymczasową bazą danych."""
    monkeypatch.setattr(database, "DEFAULT_DB_PATH", tmp_path / "app.db")
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    return at


def test_form_renders(ui):
    assert ui.title[0].value == "Praemonitus"
    assert len(ui.number_input) == 5
    assert ui.info[0].value == "No predictions yet."


def test_power_failure_prediction_and_history(ui):
    ui.number_input(key="rotational_speed_rpm").set_value(1400.0)
    ui.number_input(key="torque_nm").set_value(15.0)
    ui.button[0].click().run()
    assert not ui.exception
    assert any("FAILURE expected" in e.value for e in ui.error)
    assert len(ui.dataframe) == 1
    assert len(ui.dataframe[0].value) == 1


def test_rejects_negative_tool_wear(ui):
    ui.number_input(key="tool_wear_min").set_value(-5.0)
    ui.button[0].click().run()
    assert any("Tool wear" in e.value for e in ui.error)
    assert ui.info[0].value == "No predictions yet."
