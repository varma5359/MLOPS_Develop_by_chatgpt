import math

import pytest

from src.training.evaluate import regression_metrics
from src.training.model_selection import select_best_model


def test_model_selection_uses_lowest_validation_rmse():
    results = {
        "candidate_a": {"validation": {"rmse": 1.2}},
        "candidate_b": {"validation": {"rmse": 0.8}},
    }
    assert select_best_model(results) == "candidate_b"


@pytest.mark.parametrize("invalid_score", [float("nan"), float("inf"), -0.1])
def test_model_selection_rejects_invalid_rmse(invalid_score):
    results = {"candidate": {"validation": {"rmse": invalid_score}}}
    with pytest.raises(ValueError):
        select_best_model(results)


def test_regression_metrics_reject_non_finite_predictions():
    with pytest.raises(ValueError, match="finite"):
        regression_metrics([1.0, 2.0], [1.0, math.inf])


def test_regression_metrics_reject_mismatched_lengths():
    with pytest.raises(ValueError, match="equal non-zero"):
        regression_metrics([1.0, 2.0], [1.0])
