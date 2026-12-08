import math

import pytest

import database
from ml.predictor import FIELD_LABELS, check_input, out_of_range_fields, predict

VALID = {
    "type": "M",
    "air_temp_k": 300.0,
    "process_temp_k": 310.0,
    "rotational_speed_rpm": 1500,
    "torque_nm": 40.0,
    "tool_wear_min": 100,
}
RANGES = {
    "air_temp_k": {"min": 295.3, "max": 304.5},
    "process_temp_k": {"min": 305.7, "max": 313.8},
    "rotational_speed_rpm": {"min": 1168, "max": 2886},
    "torque_nm": {"min": 3.8, "max": 76.6},
    "tool_wear_min": {"min": 0, "max": 253},
}


def test_valid_input():
    values, errors = check_input(VALID)
    assert errors == []
    assert values["type"] == "M" and values["torque_nm"] == 40.0
    assert out_of_range_fields(values, RANGES) == []


def test_strings_and_lowercase_type_are_accepted():
    values, errors = check_input({**{k: str(v) for k, v in VALID.items()}, "type": " h "})
    assert errors == []
    assert values["type"] == "H" and values["air_temp_k"] == 300.0


@pytest.mark.parametrize(
    "field, value",
    [
        ("type", "X"),
        ("air_temp_k", 0),
        ("process_temp_k", -1),
        ("rotational_speed_rpm", 0),
        ("torque_nm", -0.1),
        ("tool_wear_min", -5),
        ("air_temp_k", math.nan),
        ("torque_nm", math.inf),
        ("torque_nm", "abc"),
    ],
)
def test_invalid_values_are_rejected(field, value):
    _, errors = check_input({**VALID, field: value})
    assert len(errors) == 1 and errors[0].startswith(FIELD_LABELS[field] + ":")


def test_error_messages_name_the_field_and_the_rule():
    _, errors = check_input({**VALID, "type": "X", "tool_wear_min": -5})
    assert errors == ["Product type: must be L, M or H", "Tool wear [min]: must be 0 or more"]


def test_missing_and_extra_fields_are_rejected():
    _, errors = check_input({k: v for k, v in VALID.items() if k != "torque_nm"})
    assert errors == ["Torque [Nm]: missing"]
    _, errors = check_input({**VALID, "operator": "Jan"})
    assert errors == ["operator: unknown field"]


def test_boundaries():
    values, errors = check_input({**VALID, "torque_nm": 0, "tool_wear_min": 0})
    assert errors == [] and values["torque_nm"] == 0
    at_edges, errors = check_input({**VALID, "air_temp_k": 295.3, "tool_wear_min": 253})
    assert errors == []
    assert out_of_range_fields(at_edges, RANGES) == []


def test_out_of_range_is_soft():
    values, errors = check_input({**VALID, "air_temp_k": 310.0, "tool_wear_min": 300})
    assert errors == []
    assert out_of_range_fields(values, RANGES) == ["air_temp_k", "tool_wear_min"]


def test_obvious_power_failure(model_and_card):
    # 15 Nm at 1400 rpm is about 2199 W, below the 3500 W power failure limit.
    values, _ = check_input({**VALID, "rotational_speed_rpm": 1400, "torque_nm": 15})
    result = predict(*model_and_card, values)
    assert result["prediction"] == 1
    assert result["derived"]["power_w"] == pytest.approx(2199.1, abs=0.1)


def test_normal_run_can_be_saved(model_and_card, tmp_path):
    values, _ = check_input(VALID)
    result = predict(*model_and_card, values)
    assert result["prediction"] == 0
    assert result["out_of_range_fields"] == []
    record_id = database.save_prediction(
        tmp_path / "p.db", result["inputs"], result["probability"], result["prediction"]
    )
    assert database.get_history(tmp_path / "p.db")[0]["id"] == record_id


def test_out_of_range_warning(model_and_card):
    values, _ = check_input({**VALID, "air_temp_k": 310.0})
    result = predict(*model_and_card, values)
    assert result["out_of_range_fields"] == ["air_temp_k"]
