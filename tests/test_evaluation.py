from src.training.evaluate import regression_metrics
from src.training.model_selection import select_best_model


def test_regression_metrics():
    metrics = regression_metrics([1, 2, 3], [1, 2, 4])
    assert metrics["rmse"] > 0
    assert metrics["mae"] > 0
    assert metrics["r2"] <= 1


def test_select_lowest_validation_rmse():
    results = {
        "a": {"validation": {"rmse": 2}},
        "b": {"validation": {"rmse": 1}},
    }
    assert select_best_model(results) == "b"
