from pathlib import Path

import pandas as pd

from src.training.train import load_model
from src.utils.logger import get_logger

LOGGER = get_logger(__name__)
FEATURE_ORDER = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population",
    "AveOccup", "Latitude", "Longitude",
]


def predict_house_value(features: dict, model_path: str | Path) -> float:
    """Load the trained pipeline and predict one property's median value."""
    model = load_model(model_path)
    frame = pd.DataFrame([features], columns=FEATURE_ORDER)
    prediction = float(model.predict(frame)[0])
    LOGGER.info("Generated house-value prediction")
    return prediction
