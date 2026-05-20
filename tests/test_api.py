import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient


@pytest.fixture
def client():
    mock_predictor = MagicMock()
    mock_predictor.sequence_length = 60
    mock_predictor.model_config = {"input_size": 10, "hidden_size": 128, "num_layers": 2, "dropout": 0.2}

    with patch("src.api.app._state", {
        "predictor": mock_predictor,
        "total_requests": 0,
        "successful_requests": 0,
        "failed_requests": 0,
        "response_times": [],
    }):
        from src.api.app import app
        yield TestClient(app)


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["model_loaded"] is True
    assert data["status"] == "ok"
    assert data["sequence_length"] == 60


def test_root_returns_endpoints(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "endpoints" in r.json()


def test_metrics_endpoint(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    data = r.json()
    assert "total_requests" in data
    assert "avg_response_time_ms" in data


def test_predict_rejects_too_few_rows(client):
    payload = {
        "symbol": "AAPL",
        "data": [
            {"date": "2024-01-01", "open": 150.0, "high": 151.0, "low": 149.0, "close": 150.5, "volume": 1000000}
        ],
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 422
