import argparse

from src.data.ingestion import load_california_housing, read_dataset
from src.data.preprocessing import split_dataset
from src.training.train import evaluate_test_set, load_model, train_and_select
from src.tracking.experiment_tracker import configure_tracking, log_experiment
from src.utils.config_loader import load_yaml
from src.utils.logger import get_logger

LOGGER = get_logger(__name__)


def run_ingestion(raw_path: str) -> None:
    load_california_housing(raw_path)


def run_preprocessing(raw_path: str, output_dir: str, params: dict | None = None) -> None:
    settings = params or load_yaml("params.yaml")
    split_dataset(
        read_dataset(raw_path), output_dir,
        test_size=float(settings.get("test_size", 0.15)),
        validation_size=float(settings.get("validation_size", 0.15)),
        random_state=int(settings.get("random_state", 42)),
    )


def run_training(data_dir: str, model_path: str, results_path: str, cv_folds: int) -> None:
    report = train_and_select(
        f"{data_dir}/train.csv", f"{data_dir}/validation.csv", model_path,
        results_path, cv_folds=cv_folds,
    )
    configure_tracking()
    selected_model = load_model(model_path)
    for name, result in report["models"].items():
        log_experiment(
            name,
            result["best_params"],
            result["validation"],
            model=selected_model if name == report["selected_model"] else None,
        )


def run_evaluation(model_path: str, test_path: str, output_path: str) -> None:
    metrics = evaluate_test_set(model_path, test_path, output_path)
    LOGGER.info("Final held-out test metrics: %s", metrics)


def main() -> None:
    parser = argparse.ArgumentParser(description="California Housing MLOps pipeline")
    parser.add_argument("stage", choices=["ingest", "preprocess", "train", "evaluate"])
    parser.add_argument("--raw-path", default="data/raw/california_housing.csv")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--model-path", default="models/best_model.joblib")
    parser.add_argument("--results-path", default="reports/evaluation/model_comparison.json")
    parser.add_argument("--test-path", default="data/processed/test.csv")
    parser.add_argument("--metrics-path", default="reports/evaluation/test_metrics.json")
    parser.add_argument("--cv-folds", type=int, default=5)
    args = parser.parse_args()
    params = load_yaml("params.yaml")
    if args.stage == "ingest":
        run_ingestion(args.raw_path)
    elif args.stage == "preprocess":
        run_preprocessing(args.raw_path, args.data_dir, params)
    elif args.stage == "train":
        run_training(
            args.data_dir, args.model_path, args.results_path,
            int(params.get("cv_folds", args.cv_folds)),
        )
    else:
        run_evaluation(args.model_path, args.test_path, args.metrics_path)


if __name__ == "__main__":
    main()
