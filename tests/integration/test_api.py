import pytest
from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app)

def test_health_check():
    """Test health check endpoint"""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_root_endpoint():
    """Test root endpoint"""
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()

def test_get_features():
    """Test getting model features"""
    response = client.get("/api/v1/features")
    assert response.status_code == 200
    data = response.json()
    assert "features" in data
    assert "threshold" in data
    assert isinstance(data["features"], list)

def test_predict_endpoint_invalid_data():
    """Test prediction with invalid data"""
    response = client.post("/api/v1/predict", json={"features": {}})
    assert response.status_code in [400, 500]
