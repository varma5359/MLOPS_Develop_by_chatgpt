from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["docs"] == "/docs"


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert "model_available" in response.json()


def test_prediction_rejects_invalid_input():
    response = client.post("/predict", json={"MedInc": -1})
    assert response.status_code == 422


def test_prediction_returns_service_unavailable_without_model(monkeypatch):
    from src.api import main

    monkeypatch.setattr(main, "MODEL_PATH", Path("missing-model.joblib"))
    payload = {
        "MedInc": 5, "HouseAge": 20, "AveRooms": 5, "AveBedrms": 1,
        "Population": 1000, "AveOccup": 3, "Latitude": 37, "Longitude": -120,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 503


def test_prediction_success(monkeypatch):
    from src.api import main

    monkeypatch.setattr(main, "predict_house_value", lambda features, path: 2.75)
    payload = {
        "MedInc": 5, "HouseAge": 20, "AveRooms": 5, "AveBedrms": 1,
        "Population": 1000, "AveOccup": 3, "Latitude": 37, "Longitude": -120,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["predicted_median_house_value"] == 2.75
