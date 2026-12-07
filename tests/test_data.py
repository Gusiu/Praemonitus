import math

import pandas as pd
import pytest

from ml import data as D


def test_checksum_matches_source_md():
    assert D.sha256_file(D.DATA_PATH) == D.EXPECTED_SHA256
    source = (D.PROJECT_ROOT / "data" / "SOURCE.md").read_text(encoding="utf-8")
    assert D.EXPECTED_SHA256 in source


def test_rows_and_columns():
    df = D.load_raw()
    assert len(df) == D.EXPECTED_ROWS
    assert list(df.columns) == list(D.COLUMN_NAMES.values())


def test_original_header():
    with open(D.DATA_PATH, encoding="utf-8-sig") as handle:
        header = handle.readline().strip().split(",")
    assert header == list(D.COLUMN_NAMES)


def test_split_is_stratified_and_disjoint():
    df = D.load_raw()
    train, test = D.split_train_test(df)
    assert len(train) == 8000 and len(test) == 2000
    assert set(train["udi"]).isdisjoint(test["udi"])
    assert abs(train[D.TARGET].mean() - test[D.TARGET].mean()) < 0.002


def test_published_rules_reproduce_flags():
    df = D.load_raw()
    agreement = D.label_consistency(df)["rule_agreement"]
    assert agreement == {"hdf": 10_000, "pwf": 10_000, "osf": 10_000}


def sample():
    return pd.DataFrame(
        {
            "type": ["M", "L"],
            "air_temp_k": [300.0, 298.1],
            "process_temp_k": [310.0, 308.6],
            "rotational_speed_rpm": [1500, 1551],
            "torque_nm": [40.0, 42.8],
            "tool_wear_min": [100, 0],
        }
    )


def test_temperature_difference():
    derived = D.compute_derived(sample())
    assert derived["temp_diff_k"].tolist() == pytest.approx([10.0, 10.5])


def test_power_by_hand():
    # 40 Nm * 1500 rpm * 2*pi/60 = 2000*pi W = 6283.19 W
    derived = D.compute_derived(sample())
    assert derived["power_w"].iloc[0] == pytest.approx(2000 * math.pi)
    assert derived["power_w"].iloc[0] == pytest.approx(6283.185, abs=1e-3)


def test_strain_by_hand():
    derived = D.compute_derived(sample())
    assert derived["strain_min_nm"].tolist() == pytest.approx([4000.0, 0.0])


def test_physics_features_add_columns_and_drop_extras():
    X = sample().assign(udi=[1, 2], twf=[0, 1])
    out = D.add_physics_features(X)
    assert "udi" not in out.columns and "twf" not in out.columns
    assert list(out.columns)[-3:] == ["temp_diff_k", "power_w", "strain_min_nm"]
    assert out.shape == (2, 9)
    assert list(out.columns) == list(D.physics_feature_names(None, None))
