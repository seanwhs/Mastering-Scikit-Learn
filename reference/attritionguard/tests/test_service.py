"""API contract tests: validation, happy path and missing-artifact handling."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from attritionguard.service import app


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """Serve with the real artifact if present, else report model_missing."""
    with TestClient(app) as c:
        yield c


VALID_PAYLOAD = {
    "age": 34,
    "department": "Engineering",
    "job_level": "Senior",
    "monthly_income": 6900,
    "tenure_months": 54,
    "overtime_hours": 11.5,
    "commute_km": 18.0,
    "engagement_score": 58.0,
    "performance_rating": "Solid",
}


def test_health_is_up(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] in {"ready", "model_missing"}


def test_predict_returns_contract_fields(client: TestClient) -> None:
    resp = client.post("/predict", json=VALID_PAYLOAD)
    if resp.status_code == 503:  # artifact not trained yet in a fresh clone
        pytest.skip("model artifact missing - run scripts/train.py first")
    body = resp.json()
    assert set(body) == {"attrition_prediction", "attrition_probability",
                         "decision_threshold", "model_version"}
    assert body["attrition_prediction"] in {0, 1}
    assert 0.0 <= body["attrition_probability"] <= 1.0


def test_predict_rejects_unknown_department(client: TestClient) -> None:
    payload = {**VALID_PAYLOAD, "department": "Quantum Legal Advisory"}
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422  # pydantic Literal rejects the value


def test_predict_rejects_impossible_age(client: TestClient) -> None:
    payload = {**VALID_PAYLOAD, "age": 110}
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422  # ge=18, le=75 constraint rejects it


def test_predict_accepts_missing_optional_fields(client: TestClient) -> None:
    payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "overtime_hours"}
    resp = client.post("/predict", json=payload)
    assert resp.status_code in {200, 503}  # None is valid; 503 only without artifact
