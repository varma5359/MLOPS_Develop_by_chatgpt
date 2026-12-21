# California Housing Price Prediction — End-to-End MLOps

A function-based regression MLOps application demonstrating the complete lifecycle: data ingestion, validation, exploratory analysis, preprocessing, model training, hyperparameter tuning, experiment tracking, data/model versioning, API serving, logging and automated tests.

## 1. Problem and dataset

The application predicts California district median house values using the public California Housing dataset distributed by scikit-learn. It contains approximately 20,640 observations, eight numeric features and the `MedHouseVal` target. The target is expressed in units of $100,000. The first ingestion run downloads the dataset and therefore requires network access.

## 2. Project architecture

```text
config/                 YAML application configuration
 data/                  raw, interim and processed data (DVC pipeline outputs)
notebooks/              reproducible exploratory analysis script
models/                 selected serialized sklearn pipeline
reports/                evaluation JSON, descriptive statistics and figures
logs/                   rotating application logs
src/data/               ingestion, validation and deterministic splits
src/features/           sklearn preprocessing pipeline
src/training/           GridSearchCV, metrics, model selection and Joblib
src/tracking/           MLflow and optional DagsHub integration
src/api/                FastAPI schemas, predictor and endpoints
src/utils/              centralized logging, YAML config and exceptions
tests/                  unit, model, pipeline and API tests
dvc.yaml                four-stage reproducible pipeline
params.yaml             reproducible pipeline parameters
.dvc/config             initialized local DVC configuration
```

## 3. Five development modules

| Module | Scope | Weight |
|---|---|---:|
| 1 | Project foundation, data ingestion, validation, EDA and splitting | 20% |
| 2 | Regression models, GridSearchCV, validation-based selection and evaluation | 30% |
| 3 | DVC stages, MLflow experiment tracking and optional DagsHub remote | 20% |
| 4 | FastAPI prediction service and request validation | 15% |
| 5 | Pytest, integration, quality checks and release documentation | 15% |
| **Total** | | **100%** |

## 4. Setup

Python 3.11 or newer is recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Run the machine learning lifecycle

Run each stage individually:

```bash
python -m src.pipeline ingest
python -m src.pipeline preprocess
python -m src.pipeline train
python -m src.pipeline evaluate
```

Or reproduce the complete pipeline using DVC:

```bash
dvc repro
```

The stages are ingestion, preprocessing, training and held-out evaluation. `params.yaml` controls the random seed, split fractions and CV folds. DVC records dependency/output hashes in `dvc.lock` after the first successful `dvc repro`.

### DVC remote storage

The repository includes local DVC initialization and pipeline configuration, but no remote is configured because a storage account and credentials are user-specific. Example remote setup:

```bash
dvc remote add -d storage s3://YOUR_BUCKET/YOUR_PREFIX
# Configure AWS credentials outside Git; do not commit keys.
dvc push
dvc pull
```

For a DagsHub-hosted DVC remote, use the remote URL and authentication instructions shown by your DagsHub repository. Do not commit tokens or cloud credentials.

## 6. Machine learning strategy

Three regression algorithms are tuned and compared:

- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor

Each candidate is wrapped in an sklearn `Pipeline` with median imputation and standard scaling. `GridSearchCV` uses the training split only and optimizes negative RMSE with cross-validation. The winning candidate is selected by the lowest validation RMSE. The test split is held out from tuning and model selection and is evaluated once after selection. RMSE, MAE and R² are saved. The selected complete preprocessing/model pipeline is serialized with Joblib.

This split-first approach and pipeline-contained preprocessing prevent validation/test leakage into fitted preprocessing statistics. For production retraining, consider a larger time-aware or geographic validation design if deployment data has temporal or spatial drift.

## 7. Experiment tracking and DagsHub

Local MLflow tracking is the default and writes to the ignored `mlruns/` directory. To connect a DagsHub repository, set these environment variables in your shell or secret manager:

```text
DAGSHUB_REPO_OWNER=your-owner
DAGSHUB_REPO_NAME=your-repository
DAGSHUB_USER_TOKEN=your-token
```

Then run the training stage. Candidate model names, best parameters and validation metrics are logged. DagsHub integration is initialized only when owner and repository are configured. A successful remote run still requires a valid DagsHub repository and token; remote authentication is not claimed by this source-only setup.

An alternative MLflow server can be configured through `MLFLOW_TRACKING_URI`.

## 8. EDA

After ingestion, run:

```bash
python notebooks/exploratory_data_analysis.py
```

The script saves descriptive statistics, a feature correlation heatmap and a target distribution plot under `reports/`.

## 9. FastAPI model serving

Train the model before starting the API:

```bash
uvicorn src.api.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for Swagger UI. Available endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Service information |
| GET | `/health` | API and model-artifact presence |
| POST | `/predict` | Predict median house value |

Example request body:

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

The response value uses the dataset's target scale (hundreds of thousands of USD). Pydantic rejects missing, out-of-range and unexpected fields. The service returns HTTP 503 if the model artifact is unavailable. This project documents local serving; no cloud deployment is claimed.

## 10. Tests and quality

```bash
pytest -v
ruff check .
```

Tests use generated temporary datasets and do not download or overwrite production data. The training test exercises all three candidate searches on a small synthetic fixture and checks Joblib model reload and held-out test metrics. API tests cover health, invalid requests, missing model and successful prediction behavior.

## 11. Logging

Application modules use Python's standard logging package with console output and a rotating `logs/application.log` file. Meaningful INFO and exception logs are used; application debugging does not use `print()`.

## 12. GitHub commit history

The implementation is organized into five module-specific commits, following the approved architecture. Secrets, virtual environments, logs and generated local MLflow runs are excluded from Git.

## 13. Known operational boundaries

- First dataset ingestion requires internet access to download the scikit-learn dataset.
- DVC pipeline configuration is committed; a DVC remote must be configured by the repository owner.
- DagsHub remote tracking requires the user's DagsHub repository and token and must be verified after configuration.
- No cloud API deployment or external storage provisioning is included.
- The API health check verifies model-file presence, not full dependency readiness.
