import json

import pandas as pd
import pytest

from src.data.preprocessing import split_dataset
from src.training.train import evaluate_test_set, load_model, train_and_select
from src.utils.exceptions import ModelArtifactError


def test_training_compares_three_models(tmp_path, sample_frame):
    paths = split_dataset(sample_frame, tmp_path / "splits")
    model_path = tmp_path / "best.joblib"
    report_path = tmp_path / "comparison.json"
    report = train_and_select(
        paths["train"], paths["validation"], model_path, report_path, cv_folds=3
    )
    assert set(report["models"]) == {
        "linear_regression", "random_forest", "gradient_boosting"
    }
    assert report["selected_model"] in report["models"]
    assert model_path.is_file()
    loaded = load_model(model_path)
    features = pd.read_csv(paths["validation"]).drop(columns=["MedHouseVal"]).iloc[:2]
    assert len(loaded.predict(features)) == 2
    assert json.loads(report_path.read_text())["selected_model"] == report["selected_model"]
    test_metrics = evaluate_test_set(
        model_path, paths["test"], tmp_path / "test_metrics.json"
    )
    assert set(test_metrics) == {"rmse", "mae", "r2"}
    assert all(pd.notna(value) for value in test_metrics.values())


def test_corrupt_model_artifact_raises_domain_error(tmp_path):
    path = tmp_path / "corrupt.joblib"
    path.write_bytes(b"not-a-joblib-file")
    with pytest.raises(ModelArtifactError, match="corrupt"):
        load_model(path)
