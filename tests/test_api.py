"""
tests/test_api.py - Unit tests for Invoice Expense Classifier API
Run: pytest tests/ -v
"""

import sys
import os
import pytest

# Make sure app is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
import numpy as np


# ── Mock the model so tests don't need a trained file ─────────────────────────

def make_mock_model(category="Logistics", confidence=0.95):
    mock = MagicMock()
    mock.predict.return_value = [category]
    # Build a proba array: one class gets high confidence
    mock.predict_proba.return_value = np.array([[confidence]])
    return mock


@pytest.fixture
def client():
    """Create test client with mocked model."""
    mock_model = make_mock_model("Logistics", 0.92)
    with patch("app.main.MODEL", mock_model):
        with patch("app.main.load_model"):  # skip actual file load
            from app.main import app
            with TestClient(app) as c:
                yield c


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestRootAndHealth:
    def test_root_returns_200(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert "message" in r.json()

    def test_health_endpoint(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


class TestPredictEndpoint:
    def test_predict_returns_category(self, client):
        r = client.post("/predict", json={"text": "Blue Dart courier charges"})
        assert r.status_code == 200
        body = r.json()
        assert "category" in body
        assert "confidence" in body
        assert body["category"] == "Logistics"

    def test_confidence_between_0_and_1(self, client):
        r = client.post("/predict", json={"text": "AWS cloud hosting bill"})
        assert r.status_code == 200
        conf = r.json()["confidence"]
        assert 0.0 <= conf <= 1.0

    def test_empty_text_returns_400(self, client):
        r = client.post("/predict", json={"text": ""})
        assert r.status_code == 400

    def test_whitespace_only_returns_400(self, client):
        r = client.post("/predict", json={"text": "   "})
        assert r.status_code == 400

    def test_missing_text_field_returns_422(self, client):
        r = client.post("/predict", json={})
        assert r.status_code == 422

    def test_long_invoice_text(self, client):
        long_text = "Purchase of bulk inventory raw materials " * 20
        r = client.post("/predict", json={"text": long_text})
        assert r.status_code == 200


class TestPreprocessing:
    def test_preprocess_lowercases(self):
        from app.main import preprocess_text
        assert preprocess_text("AWS CLOUD BILL") == "aws cloud bill"

    def test_preprocess_removes_special_chars(self):
        from app.main import preprocess_text
        result = preprocess_text("Bill #1234 @ $500!")
        assert "#" not in result
        assert "$" not in result
        assert "!" not in result

    def test_preprocess_collapses_spaces(self):
        from app.main import preprocess_text
        result = preprocess_text("hello    world")
        assert result == "hello world"
