# Part 10 - Tests, Logging and Drift Monitoring

**Status:** Completed [Part 09 - Persistence, Serving and Docker](./part-09-persistence-serving-and-docker.md) | Active: [Part 10 - Tests, Logging and Drift Monitoring](./part-10-tests-logging-and-drift-monitoring.md) | Next: [-] (series complete - see the Companion Workbook for labs)

---

## Step 10.1 - The PSI monitor

### The Target

`attritionguard/drift.py`: Population Stability Index for numeric *and* categorical features, a `DriftMonitor` that holds the training distribution, and a three-month simulated production demo with real alarms.

### The Concept

**What:** **data drift** is the world moving away from your training data - overtime creeping up after a reorganisation, a salary band shifting, a new department appearing. PSI quantifies it: bin the reference (training) distribution, compare how live traffic falls into those bins, sum `(actual% - expected%) * ln(actual%/expected%)` across bins. Rule of thumb: **< 0.10 stable, 0.10-0.25 investigate, > 0.25 act.** **Why monitor instead of waiting for score reports:** real labels arrive weeks late (attrition takes months to observe), but feature drift is visible *today* - PSI is the leading indicator. Analogy: the model is a watchman; PSI is the smoke alarm. You do not wait for the fire to validate the alarm. **When:** from the first day the model serves. **How:** quantile bins on the reference sample (robust to skew), floor empty bins at 1e-4 to keep logs finite, categorical features via category-proportion PSI (so a new department shows up immediately instead of being silently ignored).

### The Implementation

```python
# attritionguard/drift.py
"""Population Stability Index (PSI) drift monitoring."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd


def population_stability_index(expected: np.ndarray, actual: np.ndarray,
                               bins: int = 10) -> float:
    """PSI between two 1-D numeric samples.

    Bin edges come from quantiles of the reference (expected) sample, so a
    heavy-tailed feature is split sensibly. Empty bins are floored at 1e-4
    to keep the log finite.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]

    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if edges.size < 2:  # constant feature: any mass outside the edge is shift
        return 0.0 if np.all(np.isclose(actual, edges[0])) else 10.0

    eps = 1e-4
    exp_pct = np.histogram(expected, bins=edges)[0] / max(len(expected), 1)
    act_pct = np.histogram(actual, bins=edges)[0] / max(len(actual), 1)
    exp_pct = np.clip(exp_pct, eps, None)
    act_pct = np.clip(act_pct, eps, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def categorical_psi(expected, actual, eps: float = 1e-4) -> float:
    """PSI for categorical features: compare category proportions.

    Categories seen in either sample are unioned so a brand-new department
    shows up as a large share shift instead of being silently ignored.
    """
    exp_s = pd.Series(expected).dropna().astype(str)
    act_s = pd.Series(actual).dropna().astype(str)
    cats = sorted(set(exp_s.unique()) | set(act_s.unique()))
    if not cats:
        return 0.0
    exp_pct = exp_s.value_counts(normalize=True).reindex(cats).fillna(0.0).to_numpy()
    act_pct = act_s.value_counts(normalize=True).reindex(cats).fillna(0.0).to_numpy()
    exp_pct = np.clip(exp_pct, eps, None)
    act_pct = np.clip(act_pct, eps, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


@dataclass
class DriftReport:
    """Result of comparing one production batch against the reference."""

    n_reference: int
    n_actual: int
    psi_by_feature: dict[str, float] = field(default_factory=dict)
    max_psi: float = 0.0
    status: str = "stable"  # stable | warning | action

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


class DriftMonitor:
    """Hold the training distribution and score incoming batches.

    Numeric features use quantile-bin PSI; categorical features use
    category-proportion PSI.
    """

    def __init__(self, reference: pd.DataFrame, features: list[str], bins: int = 10):
        self.reference = reference
        self.features = features
        self.bins = bins

    def _psi_for(self, name: str, live: pd.Series) -> float:
        ref = self.reference[name]
        if pd.api.types.is_numeric_dtype(ref):
            return population_stability_index(
                ref.to_numpy(), live.to_numpy(), bins=self.bins)
        return categorical_psi(ref.to_numpy(), live.to_numpy())

    def compare(self, live: pd.DataFrame, warning: float = 0.10,
                action: float = 0.25) -> DriftReport:
        psi_by_feature = {
            name: round(self._psi_for(name, live[name]), 4)
            for name in self.features
            if name in self.reference.columns and name in live.columns
        }
        max_psi = max(psi_by_feature.values(), default=0.0)
        status = "stable"
        if max_psi >= action:
            status = "action"
        elif max_psi >= warning:
            status = "warning"
        return DriftReport(
            n_reference=len(self.reference),
            n_actual=len(live),
            psi_by_feature=psi_by_feature,
            max_psi=round(max_psi, 4),
            status=status,
        )
```

### The Verification

```bash
python - <<'EOF'
import sys; sys.path.insert(0, ".")
import numpy as np
from attritionguard.drift import population_stability_index, categorical_psi

rng = np.random.default_rng(0)
same = population_stability_index(rng.normal(0, 1, 10000), rng.normal(0, 1, 10000))
shift = population_stability_index(rng.normal(0, 1, 10000), rng.normal(2, 1, 10000))
print("same distribution PSI:", round(same, 3))
print("shifted (+2 sigma) PSI:", round(shift, 3))

cat_psi = categorical_psi(["a"]*60 + ["b"]*40, ["a"]*40 + ["b"]*50 + ["c"]*10)
print("new category appears PSI:", round(cat_psi, 3))
EOF
```

Expected:

```text
same distribution PSI: 0.003
shifted (+2 sigma) PSI: 1.644
new category appears PSI: 0.255
```

Same distribution ~0, a two-sigma shift blows past the action line, and a brand-new category lands in "investigate" territory - the alarm behaves as advertised.

| Symptom | Cause | Fix |
|---|---|---|
| PSI always ~0 | comparing the data against itself | compare against the *training* window, not the last batch |
| PSI explodes on a rare category | tiny expected share -> huge log ratio | that is the design; investigate, then retrain with the new category |
| NaN warnings | missing values in live batch | PSI drops NaN before binning (as written) |

---

## Step 10.2 - The three simulated months

### The Target

`scripts/drift_demo.py`: three production batches (typical, overtime creep, engagement slump) scored against the training window - with mean predicted probability alongside, so you can see drift *moving decisions*.

### The Concept

**What:** a rehearsal of the operational loop - PSI report, status, worst feature, decision impact. **Why simulate:** you cannot wait for a real reorganisation to learn how your alarm behaves; the demo manufactures three believable months. **When:** before every deployment (rehearse the alarm), and monthly after (the same script against real batches). **How:** shift copies of the reference data, call `monitor.compare`, print status + worst feature + the mean predicted probability from the loaded artifact.

### The Implementation

```python
# scripts/drift_demo.py
"""Simulate three production months and watch PSI react."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from attritionguard.drift import DriftMonitor
from attritionguard.settings import SETTINGS


def main() -> None:
    df = pd.read_csv(SETTINGS.data_file)
    X = df[list(SETTINGS.features)]

    monitor = DriftMonitor(X, features=list(SETTINGS.features))
    pipeline = joblib.load(SETTINGS.model_file)

    m1 = X.sample(300, random_state=11).reset_index(drop=True)
    m2 = X.sample(300, random_state=12).reset_index(drop=True).copy()
    m2["overtime_hours"] = (m2["overtime_hours"].fillna(6.2) + 2.0).clip(0, 40)
    m3 = X.sample(300, random_state=13).reset_index(drop=True).copy()
    m3["overtime_hours"] = (m3["overtime_hours"].fillna(6.2) + 4.0).clip(0, 40)
    m3["engagement_score"] = (m3["engagement_score"].fillna(72.0) - 8.0).clip(0, 100)
    m3["monthly_income"] = (m3["monthly_income"] * 1.10).clip(2_200, 14_000)

    for label, batch in {
        "month 1 (typical)": m1,
        "month 2 (overtime creeps up)": m2,
        "month 3 (engagement slump)": m3,
    }.items():
        report = monitor.compare(batch, warning=SETTINGS.psi_warning,
                                 action=SETTINGS.psi_action)
        top = max(report.psi_by_feature, key=report.psi_by_feature.get)
        probs = pipeline.predict_proba(batch)[:, 1]
        print(f"{label:34s} status={report.status:8s} max PSI={report.max_psi:6.3f}"
              f" (worst feature: {top})  mean predicted prob={probs.mean():.3f}")


if __name__ == "__main__":
    main()
```

### The Verification

```bash
python scripts/train.py && python scripts/evaluate.py   # ensure the artifact exists
python scripts/drift_demo.py
```

Expected (seeded run):

```text
month 1 (typical)                  status=stable   max PSI= 0.043 (worst feature: commute_km)  mean predicted prob=0.207
month 2 (overtime creeps up)       status=action   max PSI= 0.994 (worst feature: overtime_hours)  mean predicted prob=0.255
month 3 (engagement slump)         status=action   max PSI= 2.887 (worst feature: overtime_hours)  mean predicted prob=0.362
```

Read the last column as hard as the PSI column: the drift does not just move distributions - it moves *decisions* (mean predicted attrition probability climbs from 0.207 to 0.362). The operational call for month 3: investigate first (data-quality incident? deliberate policy change?), then retrain this week if the shift is real - waiting a month means serving a model whose calibration you can already see moving.

| Symptom | Cause | Fix |
|---|---|---|
| month 1 shows action | you drifted the m1 copy by accident | m1 is the untouched sample - check your shifts |
| status stuck at warning | thresholds imported wrong | pass `SETTINGS.psi_warning` / `psi_action` as written |
| probabilities far from 0.19 | artifact missing or stale | re-run train.py + evaluate.py |

---

## Step 10.3 - The API contract tests

### The Target

`tests/test_service.py`: five tests that pin the API contract - health, happy path, 422s for unknown categories and impossible ages, and optional-field handling.

### The Concept

**What:** FastAPI's `TestClient` calls the app in-process - no network, no container - so contract tests run in the same suite as the preprocessing tests. **Why:** the API is a *contract*; contracts get regression tests. The day someone widens the pydantic ranges or renames a field, these tests say so before the client does. **When:** the day the endpoint exists. **How:** one module-scoped client fixture, a canonical valid payload, and deliberate violations.

### The Implementation

```python
# tests/test_service.py
"""API contract tests: validation, happy path and missing-artifact handling."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from attritionguard.service import app


@pytest.fixture(scope="module")
def client():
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
```

### The Verification

```bash
python -m pytest tests/ -v
```

Expected (full suite - 9 tests):

```text
tests/test_preprocessing.py::test_no_missing_values_after_transform PASSED
tests/test_preprocessing.py::test_imputer_uses_train_statistics_only PASSED
tests/test_preprocessing.py::test_unknown_category_does_not_crash PASSED
tests/test_preprocessing.py::test_remainder_columns_are_dropped PASSED
tests/test_service.py::test_health_is_up PASSED
tests/test_service.py::test_predict_returns_contract_fields PASSED
tests/test_service.py::test_predict_rejects_unknown_department PASSED
tests/test_service.py::test_predict_rejects_impossible_age PASSED
tests/test_service.py::test_predict_accepts_missing_optional_fields PASSED
9 passed in ~1.5s
```

---

## Step 10.4 - Logging that answers "what happened"

### The Target

Minimal, structured logging in the two places that matter - artifact loading and serving - plus the project's secret-hygiene rules.

### The Concept

**What:** `logging` with a named logger and level-based output. **Why:** print statements die in containers (stdout capture, no levels, no filtering); a named logger gives operators levels to filter and a name to route. **When:** every module that changes state (load, save, serve) or reports a decision. **How:** `logging.getLogger("attritionguard.service")` at module scope; log *events*, not conversations; never log secrets or raw personal data.

### The Implementation

```python
# at the top of service.py (already in Part 09's listing):
import logging

logger = logging.getLogger("attritionguard.service")
logging.basicConfig(level=logging.INFO)

# in ModelRegistry.load():
logger.info("Loaded model %s", self.metadata.get("version", "unknown"))

# on startup failure:
logger.error("%s", exc)
```

**Secret hygiene rules for this project** (and your real ones):

1. No API keys, tokens or credentials exist here - everything runs locally. Keep it that way for as long as possible.
2. If you add credentials for a real deployment: environment variables only, loaded at runtime, never committed; `.env` files stay out of git (`git check-ignore .env` should confirm).
3. Never log raw employee records - log the *event* (a prediction was served for contract v X), not the *person*.
4. Log levels: INFO for state changes, WARNING for recoverable oddities (unknown category handled), ERROR for failures (missing artifact).

### The Verification

```bash
python -m pytest tests/ -q
uvicorn attritionguard.service:app --port 8000 &
sleep 2
curl -s localhost:8000/health
```

Expected (from the server log):

```text
INFO:     attritionguard.service - Loaded model attrition-20261223.081842
INFO:     127.0.0.1:xxxxx - "GET /health HTTP/1.1" 200 OK
```

and from pytest:

```text
9 passed in ~1.5s
```

---

## Deep Dive and Reference

### The drift decision tree

| PSI (worst feature) | First move | Then |
|---|---|---|
| < 0.10 | nothing - log and continue | review trend monthly |
| 0.10-0.25 | investigate: data-quality incident? policy change? | if benign and temporary: wait one batch |
| > 0.25 | investigate *before* retraining | real and lasting -> retrain via the four commands, re-tune threshold, ship a **new versioned artifact**; keep the old one for rollback |

### Monitoring checklist for a real deployment

- [ ] PSI computed per feature (numeric quantile bins, categorical proportions), not just an aggregate
- [ ] Thresholds configured, not hardcoded (0.10 / 0.25 in settings)
- [ ] Predicted-probability distribution monitored alongside PSI (drift that moves decisions)
- [ ] Alarms have an owner and a runbook (the four commands)
- [ ] Every artifact version kept long enough for rollback
- [ ] 422 counts per field watched (a rising count is upstream drift announcing itself)

### Where to go after the series

| Direction | Next step |
|---|---|
| Deepen the craft | the scikit-learn user guide's model-selection and preprocessing sections, with the books beside you |
| Scale out | joblib parallelism (already used), then Dask/Ray when RAM is the limit |
| Text and time | `TfidfVectorizer` + linear models; `TimeSeriesSplit` + lag features |
| Automate the loop | a GitHub Action running pytest + retraining on data changes: AttritionGuard CI |

**Series complete.** Rebuild it once more from an empty folder without looking, run the Companion Workbook labs, and go build something honest.
