from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.ingestion import TARGET_COLUMN
from src.data.validation import validate_dataset
from src.utils.logger import get_logger

LOGGER = get_logger(__name__)


def split_dataset(
    frame: pd.DataFrame,
    output_dir: str | Path,
    test_size: float = 0.15,
    validation_size: float = 0.15,
    random_state: int = 42,
) -> dict[str, Path]:
    """Create deterministic, disjoint train, validation and test splits."""
    validate_dataset(frame)
    if not 0 < test_size < 1 or not 0 < validation_size < 1:
        raise ValueError("Split sizes must be between zero and one")
    if test_size + validation_size >= 1:
        raise ValueError("Test and validation fractions must sum to less than one")
    train_validation, test = train_test_split(
        frame, test_size=test_size, random_state=random_state
    )
    relative_validation = validation_size / (1 - test_size)
    train, validation = train_test_split(
        train_validation, test_size=relative_validation, random_state=random_state
    )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, subset in (("train", train), ("validation", validation), ("test", test)):
        path = destination / f"{name}.csv"
        subset.to_csv(path, index=False)
        paths[name] = path
        LOGGER.info("Wrote %s split: %s rows", name, len(subset))
    return paths


def load_split(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load a split and separate features from its target."""
    frame = pd.read_csv(path)
    validate_dataset(frame)
    return frame.drop(columns=[TARGET_COLUMN]), frame[TARGET_COLUMN]
