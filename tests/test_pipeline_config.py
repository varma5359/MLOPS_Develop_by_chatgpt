from src.utils.config_loader import load_yaml


def test_pipeline_parameters_are_loaded():
    parameters = load_yaml("params.yaml")
    assert parameters["random_state"] == 42
    assert 0 < parameters["test_size"] < 1
    assert 0 < parameters["validation_size"] < 1
    assert parameters["cv_folds"] >= 2
