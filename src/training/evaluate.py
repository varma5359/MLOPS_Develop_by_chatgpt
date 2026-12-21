import json
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.utils.logger import get_logger

LOGGER = get_logger(__name__)


def regression_metrics(actual, predicted) -> dict[str, float]:
    """Calculate RMSE, MAE and R-squared for regression predictions."""
    metrics = {
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mae": float(mean_absolute_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
    }
    LOGGER.info("Regression metrics: %s", metrics)
    return metrics


def save_metrics(metrics: dict, output_path: str | Path) -> Path:
    """Persist metrics as formatted JSON."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return destination
