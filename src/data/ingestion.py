from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_california_housing

from src.utils.logger import get_logger

LOGGER = get_logger(__name__)
TARGET_COLUMN = "MedHouseVal"


def load_california_housing(output_path: str | Path) -> Path:
    """Download the public California Housing dataset and save it as CSV."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    dataset = fetch_california_housing(as_frame=True)
    dataset.frame.to_csv(output, index=False)
    LOGGER.info("Saved %s rows to %s", len(dataset.frame), output)
    return output


def read_dataset(path: str | Path) -> pd.DataFrame:
    """Read a CSV dataset from disk."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Dataset not found: {source}")
    frame = pd.read_csv(source)
    LOGGER.info("Loaded dataset with shape %s", frame.shape)
    return frame
