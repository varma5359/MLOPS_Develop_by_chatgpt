# California Housing Price Prediction — End-to-End MLOps

A function-based regression MLOps application demonstrating data ingestion, validation, preprocessing, model training, experiment tracking, DVC pipelines, FastAPI inference, logging and automated tests.

## Quick start

Python 3.11+ is recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pytest -q
ruff check src tests --select E4,E7,E9,F
```

## Pipeline

```bash
python -m src.pipeline ingest
python -m src.pipeline preprocess
python -m src.pipeline train
python -m src.pipeline evaluate
# Or run the full DVC pipeline:
dvc repro
```

The application uses the California Housing dataset, exact feature-schema validation, deterministic train/validation/test splits, sklearn preprocessing pipelines, Linear Regression, Random Forest and Gradient Boosting. GridSearchCV tunes on training data, validation RMSE selects the candidate, and the held-out test split is evaluated only after selection.

## API

```bash
uvicorn src.api.main:app --reload
```

Swagger UI: http://127.0.0.1:8000/docs

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Service information |
| GET | `/health/live` | Liveness; confirms the API process responds |
| GET | `/health/ready` | Readiness; loads and validates the model artifact |
| GET | `/health` | Backward-compatible alias for readiness |
| POST | `/predict` | Validated house-value prediction |

Readiness returns HTTP 503 when the model is missing, corrupt, incompatible or not loadable. Prediction input rejects missing, unexpected, out-of-range and non-finite values. Model artifact errors return HTTP 503; unexpected inference failures return a sanitized HTTP 500.

Example request:

```json
{
  "MedInc": 5.0,
  "HouseAge": 20.0,
  "AveRooms": 5.0,
  "AveBedrms": 1.0,
  "Population": 1000.0,
  "AveOccup": 3.0,
  "Latitude": 37.0,
  "Longitude": -120.0
}
```

The target is expressed in hundreds of thousands of USD.

## Experiment tracking

MLflow uses a local `mlruns/` store by default. Candidate runs record best parameters and validation metrics; the selected fitted sklearn pipeline is also logged as an MLflow model artifact. Set `MLFLOW_TRACKING_URI` to use a remote tracking server, or configure `DAGSHUB_REPO_OWNER`, `DAGSHUB_REPO_NAME` and `DAGSHUB_USER_TOKEN` for DagsHub. Keep credentials in environment variables or a secret manager, never in Git.

## DVC storage

The DVC pipeline is configured with ingestion, preprocessing, training and evaluation stages. A DVC remote is not provisioned in this repository; configure one with your own storage account before running `dvc push` or `dvc pull`. The first dataset ingestion requires network access.

## Automated quality checks

GitHub Actions workflow `.github/workflows/ci.yml` runs on pushes and pull requests targeting `main`. It installs the declared dependencies, compiles Python modules, runs Ruff checks, parses the DVC YAML and executes pytest. CI results must be green before merging.

## Scope and limitations

- DVC remote storage, DagsHub credentials and remote authentication are owner-configured and must be verified in the target environment.
- No cloud API deployment or external storage provisioning is included.
- Joblib artifacts must only be loaded from trusted sources; pickle-based formats can execute code during deserialization.
- The first full pipeline run downloads the public dataset and may take time while tuning the model candidates.
