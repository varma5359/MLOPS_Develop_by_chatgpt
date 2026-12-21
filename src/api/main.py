import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, status

from src.api.predictor import predict_house_value
from src.api.schemas import HouseFeatures, PredictionResponse
from src.utils.exceptions import ModelArtifactError
from src.utils.logger import get_logger

LOGGER = get_logger(__name__)
MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/best_model.joblib"))
app = FastAPI(
    title="California Housing Price API",
    description="Regression inference service for California median house values.",
    version="1.1.0",
)


@app.get("/", tags=["system"])
def root() -> dict:
    return {"service": "California Housing Price API", "docs": "/docs"}


@app.get("/health/live", tags=["system"])
def liveness() -> dict:
    """Liveness probe: the API process is responding."""
    return {"status": "alive"}


@app.get("/health/ready", tags=["system"])
@app.get("/health", tags=["system"], include_in_schema=False)
def readiness() -> dict:
    """Readiness probe: a usable model artifact can be loaded."""
    try:
        from src.training.train import load_model

        load_model(MODEL_PATH)
    except (ModelArtifactError, FileNotFoundError) as error:
        LOGGER.warning("Readiness check failed: %s", error)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model artifact is not ready",
        ) from error
    return {"status": "ready", "model_available": True}


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict(payload: HouseFeatures) -> PredictionResponse:
    try:
        value = predict_house_value(payload.model_dump(), MODEL_PATH)
        return PredictionResponse(predicted_median_house_value=value)
    except ModelArtifactError as error:
        LOGGER.exception("API prediction request failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Prediction model is unavailable",
        ) from error
    except Exception as error:
        LOGGER.exception("Unexpected prediction error")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction failed",
        ) from error
