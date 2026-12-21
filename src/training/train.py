import json
from pathlib import Path

import joblib
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from src.data.preprocessing import load_split
from src.features.build_features import build_preprocessor
from src.training.evaluate import regression_metrics, save_metrics
from src.training.model_selection import select_best_model
from src.utils.exceptions import ModelArtifactError
from src.utils.logger import get_logger

LOGGER = get_logger(__name__)


def model_search_spaces(random_state: int = 42) -> dict:
    """Return three regression estimators and their tuning grids."""
    return {
        "linear_regression": (
            LinearRegression(),
            {"model__fit_intercept": [True, False]},
        ),
        "random_forest": (
            RandomForestRegressor(random_state=random_state, n_jobs=-1),
            {
                "model__n_estimators": [100, 200],
                "model__max_depth": [None, 12],
                "model__min_samples_leaf": [1, 2],
            },
        ),
        "gradient_boosting": (
            GradientBoostingRegressor(random_state=random_state),
            {
                "model__n_estimators": [100, 200],
                "model__learning_rate": [0.03, 0.1],
                "model__max_depth": [2, 3],
            },
        ),
    }


def train_and_select(
    train_path: str | Path,
    validation_path: str | Path,
    model_path: str | Path,
    results_path: str | Path,
    cv_folds: int = 5,
    random_state: int = 42,
) -> dict:
    """Tune on train, select on validation RMSE, and serialize the winner."""
    x_train, y_train = load_split(train_path)
    x_validation, y_validation = load_split(validation_path)
    if cv_folds < 2 or len(x_train) < cv_folds:
        raise ValueError("Training rows must be at least two and cover all CV folds")

    results = {}
    fitted_models = {}
    for name, (estimator, grid) in model_search_spaces(random_state).items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(list(x_train.columns))),
            ("model", estimator),
        ])
        search = GridSearchCV(
            pipeline, param_grid=grid, scoring="neg_root_mean_squared_error",
            cv=cv_folds, n_jobs=-1, refit=True, error_score="raise",
        )
        search.fit(x_train, y_train)
        validation_metrics = regression_metrics(
            y_validation, search.best_estimator_.predict(x_validation)
        )
        results[name] = {
            "best_params": search.best_params_,
            "best_cv_rmse": float(-search.best_score_),
            "validation": validation_metrics,
        }
        fitted_models[name] = search.best_estimator_
        LOGGER.info("Completed GridSearchCV for %s", name)

    best_name = select_best_model(results)
    artifact = Path(model_path)
    artifact.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted_models[best_name], artifact)
    report = {"selected_model": best_name, "models": results}
    output = Path(results_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    LOGGER.info("Selected %s using validation RMSE", best_name)
    return report


def load_model(model_path: str | Path):
    """Load a serialized sklearn pipeline and normalize corrupt-artifact errors."""
    path = Path(model_path)
    if not path.is_file():
        raise ModelArtifactError(f"Model artifact not found: {path}")
    try:
        model = joblib.load(path)
    except Exception as error:
        LOGGER.exception("Could not deserialize model artifact: %s", path)
        raise ModelArtifactError("Model artifact is corrupt or incompatible") from error
    if not callable(getattr(model, "predict", None)):
        raise ModelArtifactError("Model artifact does not expose a predict method")
    return model


def evaluate_test_set(
    model_path: str | Path, test_path: str | Path, output_path: str | Path
) -> dict:
    """Evaluate the selected model once against the untouched test split."""
    model = load_model(model_path)
    x_test, y_test = load_split(test_path)
    metrics = regression_metrics(y_test, model.predict(x_test))
    save_metrics(metrics, output_path)
    return metrics
