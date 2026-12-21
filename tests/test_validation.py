import pytest

from src.data.validation import validate_dataset
from src.utils.exceptions import DataValidationError


def test_valid_dataset(sample_frame):
    assert validate_dataset(sample_frame).equals(sample_frame)


def test_empty_dataset_rejected(sample_frame):
    with pytest.raises(DataValidationError):
        validate_dataset(sample_frame.iloc[0:0])


def test_missing_values_rejected(sample_frame):
    sample_frame.loc[0, "MedInc"] = float("nan")
    with pytest.raises(DataValidationError):
        validate_dataset(sample_frame)


def test_missing_target_rejected(sample_frame):
    with pytest.raises(DataValidationError):
        validate_dataset(sample_frame.drop(columns=["MedHouseVal"]))


def test_negative_target_rejected(sample_frame):
    sample_frame.loc[0, "MedHouseVal"] = -1
    with pytest.raises(DataValidationError):
        validate_dataset(sample_frame)


def test_infinite_values_rejected(sample_frame):
    sample_frame.loc[0, "MedInc"] = float("inf")
    with pytest.raises(DataValidationError):
        validate_dataset(sample_frame)


def test_non_numeric_features_rejected(sample_frame):
    sample_frame["category"] = "unknown"
    with pytest.raises(DataValidationError):
        validate_dataset(sample_frame)
