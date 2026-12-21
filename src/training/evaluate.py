import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.utils.logger import get_logger

LOGGER = get_logger(__name__)


def regression_metrics(actual, predicted) -> dict[str, float]:
    """Calculate finite RMSE, MAE and R-squared regression metrics."""
    actual_values = np.asarray(actual, dtype=float).reshape(-1)
    predicted_values = np.asarray(predicted, dtype=float).reshape(-1)
    if actual_values.size == 0 or actual_values.size != predicted_values.size:
        raise ValueError("Actual and predicted values must have equal non-zero lengths")
    if not np.isfinite(actual_values).all() or not np.isfinite(predicted_values).all():
        raise ValueError("Actual and predicted values must be finite")

    metrics = {
        "rmse": float(np.sqrt(mean_squared_error(actual_values, predicted_values))),
        "mae": float(mean_absolute_error(actual_values, predicted_values)),
        "r2": float(r2_score(actual_values, predicted_values)),
    }
    if not all(math.isfinite(value) for value in metrics.values()):
        raise ValueError("Regression metrics contain non-finite values")
    LOGGER.info("Regression metrics: %s", metrics)
    return metrics


def save_metrics(metrics: dict, output_path: str | Path) -> Path:
    """Persist metrics as formatted JSON after validating numeric values."""
    if not metrics or not all(
        isinstance(value, (int, float)) and math.isfinite(value)
        for value in metrics.values()
    ):
        raise ValueError("Metrics must contain finite numeric values")
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    return destination
