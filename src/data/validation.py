import numpy as np
import pandas as pd

from src.data.ingestion import TARGET_COLUMN
from src.utils.exceptions import DataValidationError
from src.utils.logger import get_logger

LOGGER = get_logger(__name__)
FEATURE_COLUMNS = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]
EXPECTED_COLUMN_ORDER = FEATURE_COLUMNS + [TARGET_COLUMN]
EXPECTED_COLUMNS = set(EXPECTED_COLUMN_ORDER)


def validate_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate the exact California Housing regression data contract."""
    if not isinstance(frame, pd.DataFrame):
        raise DataValidationError("Input must be a pandas DataFrame")
    if frame.empty:
        raise DataValidationError("Dataset must not be empty")
    if frame.columns.duplicated().any():
        raise DataValidationError("Duplicate column names are not allowed")

    actual_columns = set(frame.columns)
    missing = EXPECTED_COLUMNS - actual_columns
    unexpected = actual_columns - EXPECTED_COLUMNS
    if missing or unexpected:
        raise DataValidationError(
            f"Invalid dataset schema; missing={sorted(map(str, missing))}, "
            f"unexpected={sorted(map(str, unexpected))}"
        )
    if list(frame.columns) != EXPECTED_COLUMN_ORDER:
        raise DataValidationError(
            "Dataset columns must follow the canonical feature and target order"
        )
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in frame.dtypes):
        raise DataValidationError("All features and target must be numeric")
    try:
        values = frame[EXPECTED_COLUMN_ORDER].to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise DataValidationError("Dataset values must be numeric") from error
    if not np.isfinite(values).all():
        raise DataValidationError("Dataset contains missing or infinite values")
    if (frame[TARGET_COLUMN] < 0).any():
        raise DataValidationError("House price target must be non-negative")
    LOGGER.info("Dataset validation passed")
    return frame
