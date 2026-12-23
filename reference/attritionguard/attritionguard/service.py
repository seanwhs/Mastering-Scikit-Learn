"""FastAPI inference service.

Contract-first serving:

* the request body is validated by pydantic (types, ranges, allowed values);
* the trained pipeline (preprocessing + model in one artifact) is loaded once;
* responses always carry the model version and the decision threshold so
  every prediction is auditable.
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import Literal

import joblib
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field, field_validator

from attritionguard import __version__
from attritionguard.settings import SETTINGS

logger = logging.getLogger("attritionguard.service")
logging.basicConfig(level=logging.INFO)

# ── Request / response contracts ────────────────────────────────────────


class EmployeeFeatures(BaseModel):
    """One employee row - the exact feature contract, nothing more."""

    age: int = Field(ge=18, le=75)
    department: Literal[
        "Engineering", "Sales", "Customer Support", "Finance", "Operations", "People Ops"
    ]
    job_level: Literal["Junior", "Associate", "Senior", "Lead", "Principal"]
    monthly_income: int = Field(ge=0, le=50_000)
    tenure_months: int = Field(ge=0, le=600)
    overtime_hours: float | None = Field(default=None, ge=0, le=100)
    commute_km: float = Field(ge=0, le=200)
    engagement_score: float | None = Field(default=None, ge=0, le=100)
    performance_rating: Literal["Developing", "Solid", "Outstanding"]

    model_config = {"json_schema_extra": {
        "examples": [{
            "age": 34,
            "department": "Engineering",
            "job_level": "Senior",
            "monthly_income": 6_900,
            "tenure_months": 54,
            "overtime_hours": 11.5,
            "commute_km": 18.0,
            "engagement_score": 58.0,
            "performance_rating": "Solid",
        }]
    }}


class PredictionResponse(BaseModel):
    attrition_prediction: int
    attrition_probability: float
    decision_threshold: float
    model_version: str


# ── App state ───────────────────────────────────────────────────────────


class ModelRegistry:
    """Load the artifact once at startup; serve from memory."""

    def __init__(self) -> None:
        self.pipeline = None
        self.metadata: dict = {}

    def load(self) -> None:
        if not SETTINGS.model_file.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {SETTINGS.model_file}. "
                "Run scripts/train.py first."
            )
        self.pipeline = joblib.load(SETTINGS.model_file)
        if SETTINGS.metadata_file.exists():
            self.metadata = json.loads(SETTINGS.metadata_file.read_text())
        logger.info("Loaded model %s", self.metadata.get("version", "unknown"))

    def predict_record(self, record: dict, threshold: float) -> dict:
        import pandas as pd

        frame = pd.DataFrame([record])
        prob = float(self.pipeline.predict_proba(frame)[:, 1][0])
        return {
            "attrition_prediction": int(prob >= threshold),
            "attrition_probability": round(prob, 4),
            "decision_threshold": threshold,
            "model_version": self.metadata.get("version", __version__),
        }


registry = ModelRegistry()

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        registry.load()
    except FileNotFoundError as exc:
        logger.error("%s", exc)  # service still boots so /health can report the problem
    yield


app = FastAPI(
    title="AttritionGuard Inference API",
    description="Employee attrition predictions served from a scikit-learn pipeline",
    version=__version__,
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    ready = registry.pipeline is not None
    return {
        "status": "ready" if ready else "model_missing",
        "model_version": registry.metadata.get("version"),
        "sklearn_project_version": __version__,
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    responses={503: {"description": "model artifact not loaded"}},
)
def predict(employee: EmployeeFeatures) -> PredictionResponse:
    if registry.pipeline is None:
        raise HTTPException(status_code=503, detail="Model artifact not loaded - run scripts/train.py")
    threshold = float(registry.metadata.get("decision_threshold", SETTINGS.decision_threshold))
    result = registry.predict_record(employee.model_dump(), threshold)
    return PredictionResponse(**result)
