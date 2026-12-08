import json
from contextlib import closing

import database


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
