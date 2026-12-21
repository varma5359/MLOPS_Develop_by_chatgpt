import numpy as np
import pandas as pd

from src.data.ingestion import TARGET_COLUMN
from src.utils.exceptions import DataValidationError
from src.utils.logger import get_logger

LOGGER = get_logger(__name__)


def validate_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate the numeric regression dataset contract."""
    if frame.empty:
        raise DataValidationError("Dataset must not be empty")
    if TARGET_COLUMN not in frame.columns:
        raise DataValidationError(f"Missing target column: {TARGET_COLUMN}")
    if frame.columns.duplicated().any():
        raise DataValidationError("Duplicate column names are not allowed")
    if frame.isna().any().any():
        raise DataValidationError("Dataset contains missing values")
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in frame.dtypes):
        raise DataValidationError("All features and target must be numeric")
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise DataValidationError("Dataset contains infinite values")
    if (frame[TARGET_COLUMN] < 0).any():
        raise DataValidationError("House price target must be non-negative")
    LOGGER.info("Dataset validation passed")
    return frame
