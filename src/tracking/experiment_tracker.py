import os

from src.utils.logger import get_logger

LOGGER = get_logger(__name__)


def configure_tracking(experiment_name: str = "california-housing-regression") -> None:
    """Configure local MLflow or optional DagsHub-backed MLflow tracking."""
    import mlflow

    owner = os.getenv("DAGSHUB_REPO_OWNER")
    repository = os.getenv("DAGSHUB_REPO_NAME")
    if owner and repository:
        import dagshub

        dagshub.init(repo_owner=owner, repo_name=repository, mlflow=True)
        LOGGER.info("Initialized DagsHub MLflow integration")
    elif os.getenv("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
        LOGGER.info("Using configured MLflow tracking URI")
    else:
        mlflow.set_tracking_uri("file:./mlruns")
        LOGGER.info("Using local MLflow tracking store")
    mlflow.set_experiment(experiment_name)


def log_experiment(
    model_name: str, parameters: dict, metrics: dict, model=None
) -> None:
    """Log parameters, metrics and optionally a fitted sklearn model artifact."""
    import mlflow

    with mlflow.start_run(run_name=model_name):
        mlflow.log_params(parameters)
        mlflow.log_metrics(metrics)
        mlflow.set_tag("model_name", model_name)
        if model is not None:
            mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path="model",
                registered_model_name=None,
            )
