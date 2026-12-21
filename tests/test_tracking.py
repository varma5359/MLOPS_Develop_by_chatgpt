from contextlib import nullcontext
from types import SimpleNamespace

from src.tracking.experiment_tracker import log_experiment


def test_tracking_logs_selected_model_artifact(monkeypatch):
    logged = {}
    fake_mlflow = SimpleNamespace(
        start_run=lambda run_name: nullcontext(),
        log_params=lambda params: logged.update(params=params),
        log_metrics=lambda metrics: logged.update(metrics=metrics),
        set_tag=lambda key, value: logged.update({key: value}),
        sklearn=SimpleNamespace(
            log_model=lambda **kwargs: logged.update(model=kwargs)
        ),
    )
    monkeypatch.setitem(__import__("sys").modules, "mlflow", fake_mlflow)

    fitted_model = object()
    log_experiment(
        "random_forest",
        {"model__n_estimators": 100},
        {"rmse": 0.8, "mae": 0.6, "r2": 0.9},
        model=fitted_model,
    )

    assert logged["model"]["sk_model"] is fitted_model
    assert logged["model"]["artifact_path"] == "model"
    assert logged["model"]["registered_model_name"] is None
    assert logged["model_name"] == "random_forest"
