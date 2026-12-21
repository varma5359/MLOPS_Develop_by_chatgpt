import json

import joblib
import numpy as np
from fastapi.testclient import TestClient
from sklearn.dummy import DummyRegressor

from src.api.main import app

client = TestClient(app)
VALID_PAYLOAD = {
    "MedInc": 5, "HouseAge": 20, "AveRooms": 5, "AveBedrms": 1,
    "Population": 1000, "AveOccup": 3, "Latitude": 37, "Longitude": -120,
}


def _write_model(path, prediction=2.75):
    model = DummyRegressor(strategy="constant", constant=prediction)
    model.fit(np.zeros((3, 8)), np.array([prediction, prediction, prediction]))
    joblib.dump(model, path)
    return path


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["docs"] == "/docs"


def test_liveness_does_not_depend_on_model():
    response = client.get("/health/live")
    assert response.status_code == 200
    assert response.json() == {"status": "alive"}


def test_readiness_returns_503_without_model(monkeypatch, tmp_path):
    from src.api import main

    monkeypatch.setattr(main, "MODEL_PATH", tmp_path / "missing.joblib")
    assert client.get("/health/ready").status_code == 503


def test_readiness_accepts_loadable_model(monkeypatch, tmp_path):
    from src.api import main

    model_path = _write_model(tmp_path / "ready.joblib")
    monkeypatch.setattr(main, "MODEL_PATH", model_path)
    response = client.get("/health/ready")
    assert response.status_code == 200
    assert response.json() == {"status": "ready", "model_available": True}


def test_corrupt_model_returns_not_ready_and_prediction_503(monkeypatch, tmp_path):
    from src.api import main

    corrupt_path = tmp_path / "corrupt.joblib"
    corrupt_path.write_bytes(b"not-a-valid-joblib-artifact")
    monkeypatch.setattr(main, "MODEL_PATH", corrupt_path)
    assert client.get("/health/ready").status_code == 503
    assert client.post("/predict", json=VALID_PAYLOAD).status_code == 503


def test_prediction_rejects_invalid_input():
    assert client.post("/predict", json={"MedInc": -1}).status_code == 422


def test_prediction_rejects_non_finite_input():
    payload = {**VALID_PAYLOAD, "MedInc": float("nan")}
    response = client.post(
        "/predict",
        content=json.dumps(payload, allow_nan=True),
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 422


def test_prediction_uses_serialized_model(monkeypatch, tmp_path):
    from src.api import main

    model_path = _write_model(tmp_path / "trained-model.joblib", prediction=2.75)
    monkeypatch.setattr(main, "MODEL_PATH", model_path)
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    assert response.json()["predicted_median_house_value"] == 2.75


def test_unexpected_inference_error_is_sanitized(monkeypatch, tmp_path):
    from src.api import main

    model_path = _write_model(tmp_path / "valid-model.joblib")
    monkeypatch.setattr(main, "MODEL_PATH", model_path)

    def fail_prediction(features, path):
        raise RuntimeError("internal implementation detail")

    monkeypatch.setattr(main, "predict_house_value", fail_prediction)
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 500
    assert response.json()["detail"] == "Prediction failed"
    assert "internal implementation detail" not in response.text
