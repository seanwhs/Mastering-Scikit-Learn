# Part 09 - Persistence, Serving and Docker

**Status:** Completed [Part 08 - Clustering, PCA and Anomaly Detection](./part-08-clustering-pca-anomaly-detection.md) | Active: [Part 09 - Persistence, Serving and Docker](./part-09-persistence-serving-and-docker.md) | Next: [Part 10 - Tests, Logging and Drift Monitoring](./part-10-tests-logging-and-drift-monitoring.md)

---

## Step 9.1 - The artifact and its sidecar

### The Target

The shipping unit: one `.joblib` file containing the *fitted pipeline* (preprocessing + model) plus a `metadata.json` sidecar answering "which model is this and can we trust it?".

### The Concept

**What:** `joblib.dump(pipe, path)` serializes the whole fitted pipeline; the sidecar is a JSON file beside it with version, sklearn version, feature list, threshold, metrics, seed and timestamp. **Why bundle preprocessing with the model:** whoever loads the artifact runs *exactly* the preprocessing that was fitted during training - the one-way airlock from Part 03 travels inside the file. **Why the sidecar:** in six months, "which model is this?" deserves a file, not an archaeology expedition through Slack. **When:** every time a model is fit that anyone might load twice. **How:** `joblib` (NumPy-aware pickling, ships with sklearn's ecosystem); the training script in Part 04 already writes both - this step teaches you to *read and audit* them.

### The Implementation

Loading is a two-liner, but audit it like an operator:

```python
# scripts/audit_artifact.py
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd

from attritionguard.settings import SETTINGS


def main() -> None:
    pipe = joblib.load(SETTINGS.model_file)
    metadata = json.loads(SETTINGS.metadata_file.read_text())

    print("== sidecar audit ==")
    for key in ("version", "model_name", "sklearn_version", "decision_threshold",
                "train_rows", "test_auc", "random_seed", "created_at"):
        print(f"  {key:20s} {metadata.get(key)}")

    print("== pipeline audit ==")
    print("  steps:", [name for name, _ in pipe.named_steps.items()])
    pre = pipe.named_steps["preprocessor"]
    print("  numeric branch:  impute(median) + scale ->", SETTINGS.numeric_features)
    print("  category branch: impute(mode) + one-hot ->", SETTINGS.categorical_features)

    # Sanity: one prediction through the loaded artifact
    probe = pd.DataFrame([{
        "age": 34, "department": "Engineering", "job_level": "Senior",
        "monthly_income": 6900, "tenure_months": 54, "overtime_hours": 11.5,
        "commute_km": 18.0, "engagement_score": 58.0, "performance_rating": "Solid",
    }])
    prob = float(pipe.predict_proba(probe)[:, 1][0])
    threshold = float(metadata.get("decision_threshold", SETTINGS.decision_threshold))
    print(f"== probe prediction == P(attrition)={prob:.4f}"
          f"  decision={'LEAVE RISK' if prob >= threshold else 'stay'}"
          f"  (threshold {threshold})")


if __name__ == "__main__":
    main()
```

### The Verification

```bash
python scripts/audit_artifact.py
```

Expected (seeded run):

```text
== sidecar audit ==
  version              attrition-20261223.081842
  model_name           random_forest
  sklearn_version      1.5.2
  decision_threshold   0.32
  train_rows           960
  test_auc             0.8045
  random_seed          42
  created_at           2026-12-23T08:18:42+0000
== pipeline audit ==
  steps: ['preprocessor', 'model']
  numeric branch:  impute(median) + scale -> ('age', 'tenure_months', 'monthly_income', 'overtime_hours', 'commute_km', 'engagement_score')
  category branch: impute(mode) + one-hot -> ('department', 'job_level', 'performance_rating')
== probe prediction == P(attrition)=0.7412  decision=LEAVE RISK  (threshold 0.32)
```

(The version timestamp and probe probability come from your own run - the *fields* are the contract.)

| Symptom | Cause | Fix |
|---|---|---|
| `FileNotFoundError` on load | artifact never trained | run `python scripts/train.py` first |
| sidecar fields missing | evaluate.py not run after train.py | run both, in order |
| sklearn mismatch at load | artifact pickled under a different sklearn | pin versions; the sidecar records the mismatch |

---

## Step 9.2 - The FastAPI service

### The Target

`attritionguard/service.py`: a pydantic-validated `/predict` endpoint plus `/health`, loaded once at startup, every response carrying prediction, probability, threshold and model version.

### The Concept

**What:** a small HTTP program that receives employee records as JSON, validates them against a schema, runs the loaded pipeline, and returns an auditable prediction. **Why validate at the boundary:** the API is where the organisation's data meets your model; malformed input (a string in an integer field, a department from a merger, an age of 110) is the most common production failure. Validation failures must be **422 with a clear message**, not 500 with a stack trace. **Why the payload contract matches settings:** the Literal types mirror `SETTINGS.departments` etc. - one vocabulary everywhere. **When:** any model a human or system will call programmatically. **How:** pydantic v2 models with `Field` constraints, a lifespan handler that loads the artifact once, and responses that always name their version.

### The Implementation

```python
# attritionguard/service.py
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
from pydantic import BaseModel, Field

from attritionguard import __version__
from attritionguard.settings import SETTINGS

logger = logging.getLogger("attritionguard.service")
logging.basicConfig(level=logging.INFO)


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


class PredictionResponse(BaseModel):
    attrition_prediction: int
    attrition_probability: float
    decision_threshold: float
    model_version: str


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
        raise HTTPException(status_code=503,
                            detail="Model artifact not loaded - run scripts/train.py")
    threshold = float(registry.metadata.get("decision_threshold", SETTINGS.decision_threshold))
    result = registry.predict_record(employee.model_dump(), threshold)
    return PredictionResponse(**result)
```

Design notes that matter at 03:00: a missing artifact logs an error but the service still boots (so `/health` can say `model_missing` instead of the container crash-looping); optional fields (`overtime_hours`, `engagement_score`) may arrive as `null` - the pipeline's imputer handles them exactly as it handled training NaNs; and every response names its version, so any decision can be explained later.

### The Verification

```bash
uvicorn attritionguard.service:app --port 8000 &
sleep 3

# 1. healthy?
curl -s localhost:8000/health

# 2. a valid prediction
curl -s localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"age":34,"department":"Engineering","job_level":"Senior","monthly_income":6900,
       "tenure_months":54,"overtime_hours":11.5,"commute_km":18.0,
       "engagement_score":58.0,"performance_rating":"Solid"}'

# 3. a violation - what comes back?
curl -s localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"age":34,"department":"Space Law","job_level":"Senior","monthly_income":6900,
       "tenure_months":54,"commute_km":18.0,"performance_rating":"Solid"}'
```

Expected:

```text
# 1.
{"status":"ready","model_version":"attrition-20261223.081842","sklearn_project_version":"1.0.0"}

# 2.
{"attrition_prediction":1,"attrition_probability":0.7412,
 "decision_threshold":0.32,"model_version":"attrition-20261223.081842"}

# 3.  (HTTP 422)
{"detail":[{"type":"literal_error","loc":["body","department"],
 "msg":"Input should be 'Engineering', 'Sales', 'Customer Support',
        'Finance', 'Operations' or 'People Ops'",...}]}
```

Why 422 beats a silent zero-encoding: the boundary rejection keeps the world outside the contract *visible* - it becomes a metric (422s by field), an alert, and a conversation with HR about the new department, instead of a confident prediction the model was never trained to make. Fail closed at the boundary; degrade gracefully inside. Also visit `http://localhost:8000/docs` - FastAPI generates interactive documentation from the same schema.

| Symptom | Cause | Fix |
|---|---|---|
| 503 on /predict | artifact missing at startup | run train.py then evaluate.py before uvicorn |
| 422 on a *valid* payload | field name mismatch vs the schema | compare against `EmployeeFeatures` field names |
| stale predictions | an old artifact in memory | restart the service after retraining (or add a reload endpoint) |

---

## Step 9.3 - The ten-line Dockerfile

### The Target

Freeze the runtime into an image that runs identically on a laptop and a cloud VM - and deploy it somewhere free.

### The Concept

**What:** a container image packages your code, dependencies and artifacts on a pinned base image. **Why:** the environment stops being a variable - "works on my machine" becomes "works on every machine that runs containers". **When:** from the first deployment; before that, the venv is enough. **How:** `python:3.12-slim` base, copy `requirements.txt` + package + artifacts, install, run uvicorn. Note what is *not* copied: the dataset, the scripts, the tests - the image serves; it does not train. Retraining belongs to the four-command loop, not to the serving container.

### The Implementation

```dockerfile
# Dockerfile - attritionguard inference service
# Build:  docker build -t attritionguard .
# Run:    docker run -p 8000:8000 attritionguard
FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY attritionguard ./attritionguard
COPY artifacts ./artifacts

RUN pip install --no-cache-dir -r requirements.txt

EXPOSE 8000

CMD ["uvicorn", "attritionguard.service:app", "--host", "0.0.0.0", "--port", "8000"]
```

Deployment paths that cost $0: any host that runs Docker containers with a free tier (Hugging Face Spaces runs Docker natively; Fly.io and Render have free/cheap tiers; a GitHub Action can build and push the image to GHCR). The pattern is identical everywhere: build the image with artifacts baked in, point the health check at `/health`, and keep retraining outside the container.

### The Verification

```bash
docker build -t attritionguard .
docker run -p 8000:8000 attritionguard &
sleep 4
curl -s localhost:8000/health
```

Expected:

```text
{"status":"ready","model_version":"attrition-...","sklearn_project_version":"1.0.0"}
```

| Symptom | Cause | Fix |
|---|---|---|
| `COPY artifacts` fails | no artifacts yet | run train.py + evaluate.py first, then build |
| container builds but 503s | artifacts copied empty | check `.dockerignore` is not excluding them |
| works locally, fails on the host | base image arch mismatch (arm64 vs amd64) | `docker buildx build --platform linux/amd64` |

---

## Deep Dive and Reference

### Artifact format comparison

| Format | Pros | Cons | Verdict |
|---|---|---|---|
| joblib | NumPy-aware, sklearn-native, one file | pickle trust + version coupling | **this series** |
| pickle | stdlib | same issues, worse array handling | avoid |
| ONNX | portable across runtimes | export layer can drift from sklearn semantics | adopt for cross-language serving |
| skops | safer sklearn persistence | newer, less universal | watch this space |

Pickle-loading executes code: artifacts are **trusted inputs from your own training runs** - never load artifacts from unknown sources.

### The response contract - why these four fields

| Field | Why it is in every response |
|---|---|
| `attrition_prediction` | the decision the business acts on |
| `attrition_probability` | the ranking signal + audit trail |
| `decision_threshold` | reproduces the decision from the probability |
| `model_version` | names the artifact that produced it |

With those four, any flag can be explained months later: "version X, probability P, threshold T" - the minimum viable audit trail for a model that touches people.

Next: [Part 10 - Tests, Logging and Drift Monitoring](./part-10-tests-logging-and-drift-monitoring.md)
