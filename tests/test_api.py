"""
Unit and integration tests for FastAPI prediction service (app/main.py).
Tests API endpoints, request validation rules, and JSON logging using TestClient.

Per STUDENT_HANDBOOK.md section 9, tests do not depend on raw CSV data files.
"""

from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from app.main import app, load_model, MODEL_PATH


@pytest.fixture(scope="module")
def client():
    """Provides a TestClient instance with the lifespan model loaded."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def valid_order_payload():
    """Sample valid order payload matching all 8 schema fields."""
    return {
        "items_in_order": 15,
        "aisle_distance_m": 45.0,
        "picker_exp_months": 12.0,
        "shelf_height_m": 1.8,
        "shift_hour": 10,
        "order_weight_kg": 8.5,
        "zone_type": "ambient",
        "shift": "Morning",
    }


def test_health_endpoint(client: TestClient):
    """GET /health must return status 200 and {'status': 'ok'} per handbook."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "model_loaded" in data
    assert data["model_loaded"] is True


def test_predict_valid_order(client: TestClient, valid_order_payload):
    """POST /predict with valid payload returns 200 and a numeric prediction."""
    response = client.post("/predict", json=valid_order_payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert isinstance(data["prediction"], (int, float))
    assert data["prediction"] > 0


def test_predict_rule_items_in_order_above_70_rejected(client: TestClient, valid_order_payload):
    """Client Rule 1: items_in_order above 70 is impossible and must be rejected with 422."""
    payload = valid_order_payload.copy()
    payload["items_in_order"] = 71
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert "items_in_order" in str(response.json())


def test_predict_rule_items_in_order_boundary_70_accepted(client: TestClient, valid_order_payload):
    """Client Rule 1 Boundary: items_in_order == 70 is allowed and returns 200."""
    payload = valid_order_payload.copy()
    payload["items_in_order"] = 70
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert "prediction" in response.json()


def test_predict_rule_picker_exp_negative_rejected(client: TestClient, valid_order_payload):
    """Client Rule 2: picker_exp_months below 0 is a typing mistake and must be rejected with 422."""
    payload = valid_order_payload.copy()
    payload["picker_exp_months"] = -0.5
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert "picker_exp_months" in str(response.json())


def test_predict_rule_picker_exp_boundary_zero_accepted(client: TestClient, valid_order_payload):
    """Client Rule 2 Boundary: picker_exp_months == 0 is valid for a new picker and returns 200."""
    payload = valid_order_payload.copy()
    payload["picker_exp_months"] = 0.0
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert "prediction" in response.json()


def test_predict_missing_required_field(client: TestClient, valid_order_payload):
    """Omitting any of the 8 required fields must return 422."""
    payload = valid_order_payload.copy()
    del payload["zone_type"]
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_invalid_data_type(client: TestClient, valid_order_payload):
    """Sending non-numeric string for a numeric field must return 422."""
    payload = valid_order_payload.copy()
    payload["aisle_distance_m"] = "not_a_distance"
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_night_shift_and_uncleaned_zone_handled_by_pipeline(
    client: TestClient, valid_order_payload
):
    """The embedded pipeline handles uncleaned inputs gracefully at inference."""
    payload = valid_order_payload.copy()
    payload["zone_type"] = "chilld"  # unnormalized spelling variant
    payload["shift"] = "Night"
    payload["aisle_distance_m"] = 2500.0  # night shift cm scale
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert "prediction" in response.json()


def test_predict_model_file_not_found(monkeypatch, tmp_path):
    """Verifies load_model raises FileNotFoundError when path is invalid."""
    fake_path = tmp_path / "non_existent_model.joblib"
    with pytest.raises(FileNotFoundError):
        load_model(fake_path)
