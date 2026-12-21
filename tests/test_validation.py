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


def test_missing_feature_rejected(sample_frame):
    with pytest.raises(DataValidationError, match="missing"):
        validate_dataset(sample_frame.drop(columns=["AveRooms"]))


def test_unexpected_numeric_feature_rejected(sample_frame):
    sample_frame["unexpected_numeric"] = 123.0
    with pytest.raises(DataValidationError, match="unexpected"):
        validate_dataset(sample_frame)


def test_duplicate_columns_rejected(sample_frame):
    sample_frame.columns = list(sample_frame.columns[:-1]) + ["MedInc"]
    with pytest.raises(DataValidationError, match="Duplicate"):
        validate_dataset(sample_frame)


def test_negative_target_rejected(sample_frame):
    sample_frame.loc[0, "MedHouseVal"] = -1
    with pytest.raises(DataValidationError):
        validate_dataset(sample_frame)


def test_infinite_values_rejected(sample_frame):
    sample_frame.loc[0, "MedInc"] = float("inf")
    with pytest.raises(DataValidationError):
        validate_dataset(sample_frame)


def test_non_numeric_features_rejected(sample_frame):
    sample_frame["MedInc"] = "unknown"
    with pytest.raises(DataValidationError):
        validate_dataset(sample_frame)


def test_reordered_columns_rejected(sample_frame):
    reordered = sample_frame[["HouseAge", "MedInc", "AveRooms", "AveBedrms",
                              "Population", "AveOccup", "Latitude", "Longitude",
                              "MedHouseVal"]]
    with pytest.raises(DataValidationError, match="canonical"):
        validate_dataset(reordered)
