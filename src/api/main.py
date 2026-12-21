import os
from pathlib import Path

from fastapi import FastAPI, HTTPException

from src.api.predictor import predict_house_value
from src.api.schemas import HouseFeatures, PredictionResponse
from src.utils.exceptions import ModelArtifactError
from src.utils.logger import get_logger

LOGGER = get_logger(__name__)
MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/best_model.joblib"))
app = FastAPI(
    title="California Housing Price API",
    description="Regression inference service for California median house values.",
    version="1.0.0",
)


@app.get("/", tags=["system"])
def root() -> dict:
    return {"service": "California Housing Price API", "docs": "/docs"}


@app.get("/health", tags=["system"])
def health() -> dict:
    return {"status": "ok", "model_available": MODEL_PATH.is_file()}


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict(payload: HouseFeatures) -> PredictionResponse:
    try:
        value = predict_house_value(payload.model_dump(), MODEL_PATH)
        return PredictionResponse(predicted_median_house_value=value)
    except ModelArtifactError as error:
        LOGGER.exception("API prediction request failed")
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        LOGGER.exception("Unexpected prediction error")
        raise HTTPException(status_code=500, detail="Prediction failed") from error
