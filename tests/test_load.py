from pathlib import Path

import pandas as pd

from data.load import (
    EXPECTED_TEST_ROWS,
    EXPECTED_TRAIN_ROWS,
    PROTECTED_COLUMNS,
    TARGET_COLUMN,
    load_dataset,
    model_feature_columns,
    parse_column_names,
    split_official,
)

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def test_schema_is_parsed_from_names_file():
    columns = parse_column_names(RAW_DIR / "adult.names")
    assert len(columns) == 15
    assert columns[-1] == TARGET_COLUMN
    assert "education-num" in columns


def test_reconstruction_has_expected_rows_and_binary_target():
    frame = load_dataset(RAW_DIR)
    train, test = split_official(frame)
    assert len(train) == EXPECTED_TRAIN_ROWS
    assert len(test) == EXPECTED_TEST_ROWS
    assert set(frame[TARGET_COLUMN].unique()) == {0, 1}
    assert not frame[TARGET_COLUMN].isna().any()


def test_missing_markers_and_types_are_normalized():
    frame = load_dataset(RAW_DIR)
    assert frame["workclass"].isna().any()
    assert not frame.select_dtypes(include="string").isin(["?"]).any().any()
    assert pd.api.types.is_integer_dtype(frame["age"])


def test_protected_columns_remain_but_are_not_model_features():
    frame = load_dataset(RAW_DIR)
    features = model_feature_columns(frame)
    assert all(column in frame.columns for column in PROTECTED_COLUMNS)
    assert all(column not in features for column in PROTECTED_COLUMNS)
    assert "fnlwgt" not in features
