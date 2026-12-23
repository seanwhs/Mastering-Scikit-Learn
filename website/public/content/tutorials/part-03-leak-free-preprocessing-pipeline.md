# Part 03 - The Leak-Free Preprocessing Pipeline

**Status:** Completed [Part 02 - Generating the Dataset](./part-02-generating-the-dataset.md) | Active: [Part 03 - The Leak-Free Preprocessing Pipeline](./part-03-leak-free-preprocessing-pipeline.md) | Next: [Part 04 - Classification Models and Metrics](./part-04-classification-models-and-metrics.md)

---

## Step 3.1 - The split, in the correct order

### The Target

A 60/20/20 stratified split function that partitions the dataset **before** anything learns from it - train/validate/test, each fold with a job.

### The Concept

**What:** `train_test_split` carves rows into disjoint sets; **stratify** keeps the 19.1% attrition balance in every fold. **Why split first:** any statistic computed on the whole dataset (a median, a mean, a one-hot vocabulary) carries test-row information into training - **data leakage** - and the resulting score is a lie with great confidence. The test fold is a sealed envelope: it exists so the *final* number is honest. Analogy: the test fold is the exam kept in the safe; the validation fold is the practice exam; the training fold is the textbook. You may read the textbook freely and quiz yourself on the practice set - but the safe opens exactly once. **When:** before imputation, scaling, encoding, feature selection - everything. **How:** two nested splits (80/40 then 50/50), both stratified, both seeded.

### The Implementation

```python
# scripts/train.py will import this - but the logic lives here first:
from sklearn.model_selection import train_test_split

def split_60_20_20(X, y, seed=42):
    """Split BEFORE anything learns from the data.

    Stratification matters more than beginners expect: without it, a 19%
    minority can land unevenly (12% in validation, 24% in test), making
    model comparisons noise.
    """
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.40,                 # 40% held aside (val + test)
        stratify=y,
        random_state=seed,
    )
    relative_test = 0.20 / 0.40         # half of the held-aside 40%
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=relative_test,
        stratify=y_temp,
        random_state=seed,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
```

(You can paste this into a scratch cell to feel it; the version that ships lives in `scripts/train.py` in Part 04.)

### The Verification

```bash
python - <<'EOF'
import sys; sys.path.insert(0, ".")
import pandas as pd
from sklearn.model_selection import train_test_split
from attritionguard.settings import SETTINGS

df = pd.read_csv(SETTINGS.data_file)
y = df[SETTINGS.target_column]
X = df[list(SETTINGS.features)]
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.40, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=42)
print("sizes:", len(X_tr), len(X_val), len(X_test))
print("positive rates:",
      round(y_tr.mean(), 4), round(y_val.mean(), 4), round(y_test.mean(), 4))
print("no overlap:", len(set(X_tr.index) | set(X_val.index) | set(X_test.index)) == len(df))
EOF
```

Expected:

```text
sizes: 720 240 240
positive rates: 0.1917 0.1917 0.1875
no overlap: True
```

| Symptom | Cause | Fix |
|---|---|---|
| positive rates differ a lot | forgot `stratify=y` | add it to both splits |
| sizes 720/240/240 but rates 0.15/0.24/... | stratify only on the first split | stratify the second split too |
| `no overlap: False` | indices carried over the second split | pass `X_tmp` (already split), not the original frame |

---

## Step 3.2 - The pipeline that makes leakage impossible to write

### The Target

`attritionguard/preprocessing.py`: `build_preprocessor()` and `build_pipeline(model)` - one object that owns imputation, scaling, encoding **and** the model, fitted on training data only.

### The Concept

**What:** a `Pipeline` chains transformers and an estimator into one object with a single `fit`; a `ColumnTransformer` routes each column group to its own sub-pipeline. **Why:** leakage prevention by *construction*. Calling `pipeline.fit(X_train, y_train)` fits the imputer's medians, the scaler's means and the encoder's vocabulary **on training rows only**, then applies those frozen statistics everywhere else (validation, test, production). Without the pipeline, you must remember to fit preprocessing on train alone - every time, forever, under deadline. Architecture beats vigilance. Analogy: the pipeline is a one-way airlock between the training world and every other world - air (information) flows from train outward, never in. **When:** literally every scikit-learn workflow; there is no serious counter-argument. **How:** numeric branch = `SimpleImputer(median)` + `StandardScaler`; categorical branch = `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")`; `remainder="drop"` so IDs and targets never enter the matrix.

### The Implementation

```python
# attritionguard/preprocessing.py
"""The leak-free preprocessing pipeline.

Design rules enforced here:

1. Every transformation lives inside an sklearn Pipeline/ColumnTransformer.
2. The pipeline is fitted on TRAINING DATA ONLY - it is applied (not fitted)
   to validation, test and live traffic.
3. Imputation statistics, scaling statistics and category vocabularies are
   therefore learned exclusively from the training fold.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from attritionguard.settings import SETTINGS


def build_preprocessor(
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> ColumnTransformer:
    """Return the (unfitted) preprocessing block.

    Feature lists default to the classification contract in settings.py,
    but can be overridden (the regression experiments predict monthly_income
    and therefore exclude it from the numeric list).

    * Numeric features: median imputation -> standard scaling.
      Why median: a few extreme overtime values (crunch weeks) would drag a
      mean-based imputation up; the median is robust to outliers.
    * Categorical features: most-frequent imputation -> one-hot encoding.
      Why handle_unknown="ignore": a department that never appeared in
      training (a reorganisation, a live-data typo) produces an all-zero row
      instead of crashing the service at 03:00.
    """
    numeric = list(numeric_features or SETTINGS.numeric_features)
    categorical = list(categorical_features or SETTINGS.categorical_features)

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric),
            ("categorical", categorical_pipeline, categorical),
        ],
        remainder="drop",  # ids and targets must never leak into the model
    )


def build_pipeline(
    model,
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> Pipeline:
    """Wrap a scikit-learn estimator behind the shared preprocessor."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
            ("model", model),
        ]
    )
```

### The Verification

```bash
python - <<'EOF'
import sys; sys.path.insert(0, ".")
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from attritionguard.preprocessing import build_pipeline
from attritionguard.settings import SETTINGS

df = pd.read_csv(SETTINGS.data_file)
y = df[SETTINGS.target_column]
X = df[list(SETTINGS.features)]
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=42)

pipe = build_pipeline(LogisticRegression(max_iter=1000, random_state=42))
pipe.fit(X_tr, y_tr)

# 1. no NaN survives
Z = pipe.named_steps["preprocessor"].transform(X_test)
print("transformed shape:", Z.shape, "| NaN:", int(np.isnan(Z).sum()))

# 2. imputer statistics came from TRAIN only
imp = pipe.named_steps["preprocessor"].named_transformers_["numeric"].named_steps["imputer"]
print("medians are train medians:",
      np.allclose(imp.statistics_, X_tr[list(SETTINGS.numeric_features)].median().to_numpy(), equal_nan=True))

# 3. an unseen department does not crash
mystery = X_val.iloc[[0]].copy()
mystery["department"] = "Quantum Legal Advisory"
print("unknown dept prob:", pipe.predict_proba(mystery)[0, 1].round(4))
EOF
```

Expected:

```text
transformed shape: (240, 19) | NaN: 0
medians are train medians: True
unknown dept prob: 0.1472
```

(The exact unknown-department probability depends on the row you copy - the point is that it exists.)

| Symptom | Cause | Fix |
|---|---|---|
| `KeyError` on a column | feature list disagrees with the frame | always build X from `SETTINGS.features` |
| medians mismatch | you fitted the preprocessor outside the pipeline on other data | keep every fit inside `pipeline.fit(X_train, ...)` |
| crash on unseen category | `handle_unknown` left at default `"error"` | set `handle_unknown="ignore"` |
| shape (240, 20) instead of 19 | `remainder="passthrough"` somewhere | set `remainder="drop"` |

---

## Step 3.3 - Turn discipline into tests

### The Target

`tests/test_preprocessing.py`: four tests that make the leakage guarantees executable - and green.

### The Concept

**What:** pytest tests that pin the pipeline's promises: no NaN after transform, imputer statistics equal *train* medians, unknown categories flow through, extra columns are ignored. **Why:** a promise in a comment evaporates; a failing test blocks the merge. These four encode the most expensive lessons in applied ML. **When:** write them the day the pipeline exists - before the first model. **How:** small fixtures, direct assertions, zero mocking.

### The Implementation

```python
# tests/test_preprocessing.py
"""Leakage and robustness tests for the preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from attritionguard.data_generator import generate_employees
from attritionguard.preprocessing import build_pipeline, build_preprocessor
from attritionguard.settings import SETTINGS


@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    return generate_employees(n=300, seed=SETTINGS.random_seed)


def _split(df: pd.DataFrame):
    train = df.iloc[:200]
    rest = df.iloc[200:]
    X_cols = list(SETTINGS.features)
    return train[X_cols], train[SETTINGS.target_column], rest[X_cols], rest[SETTINGS.target_column]


def test_no_missing_values_after_transform(dataset: pd.DataFrame) -> None:
    X_train, y_train, X_rest, _ = _split(dataset)
    pipe = build_pipeline(LogisticRegression(max_iter=500))
    pipe.fit(X_train, y_train)
    transformed = pipe.named_steps["preprocessor"].transform(X_rest)
    assert not np.isnan(transformed).any(), "imputation must eliminate every NaN"


def test_imputer_uses_train_statistics_only(dataset: pd.DataFrame) -> None:
    """The medians baked into the fitted preprocessor must equal TRAIN medians."""
    X_train, y_train, _, _ = _split(dataset)
    pipe = build_pipeline(LogisticRegression(max_iter=500))
    pipe.fit(X_train, y_train)
    imputer = pipe.named_steps["preprocessor"].named_transformers_["numeric"].named_steps["imputer"]
    expected_medians = X_train[list(SETTINGS.numeric_features)].median().to_numpy()
    assert np.allclose(imputer.statistics_, expected_medians, equal_nan=True)


def test_unknown_category_does_not_crash(dataset: pd.DataFrame) -> None:
    """A department that never existed in training must not raise at serving time."""
    X_train, y_train, _, _ = _split(dataset)
    pipe = build_pipeline(LogisticRegression(max_iter=500))
    pipe.fit(X_train, y_train)
    mystery = X_train.iloc[[0]].copy()
    mystery["department"] = "Quantum Legal Advisory"
    probs = pipe.predict_proba(mystery)
    assert probs.shape == (1, 2)
    assert 0.0 <= probs[0, 1] <= 1.0


def test_remainder_columns_are_dropped(dataset: pd.DataFrame) -> None:
    """Extra columns (like ids) must be ignored: transform output is identical."""
    X_train, y_train, _, _ = _split(dataset)
    pre = build_preprocessor().fit(X_train, y_train)

    padded = X_train.copy()
    padded["employee_id"] = [f"EMP-{i}" for i in range(len(padded))]
    padded["leaky_target"] = y_train.to_numpy()  # the classic leak attempt

    base = pre.transform(X_train)
    padded_out = pre.transform(padded)
    assert base.shape == padded_out.shape
    assert np.allclose(base, padded_out), "ids/targets must never reach the model matrix"
```

### The Verification

```bash
python -m pytest tests/test_preprocessing.py -v
```

Expected:

```text
tests/test_preprocessing.py::test_no_missing_values_after_transform PASSED
tests/test_preprocessing.py::test_imputer_uses_train_statistics_only PASSED
tests/test_preprocessing.py::test_unknown_category_does_not_crash PASSED
tests/test_preprocessing.py::test_remainder_columns_are_dropped PASSED
4 passed in ~1s
```

| Symptom | Cause | Fix |
|---|---|---|
| `test_imputer_uses_train_statistics_only` fails | someone fitted the preprocessor on all data | the test is doing its job - find the stray fit |
| fixture regenerates per test | `scope="module"` missing | keep it; the generator is deterministic anyway |
| import error in tests | forgot `pip install -e .` | run it again |

---

## Deep Dive and Reference

### Imputation strategies compared

| Strategy | When | Risk |
|---|---|---|
| `median` (numeric) | skewed columns (overtime, income) | ignores missingness-as-signal |
| `mean` (numeric) | symmetric, outlier-free columns | one crunch-week tail distorts every imputed row |
| `most_frequent` (category) | nominal categories | bias toward the majority category |
| `KNNImputer` | correlated features, small data | slow at scale; leak-prone outside pipelines |
| model-native NaN (`HistGradientBoosting*`) | boosted trees | learns the best branch for NaN - no imputer needed |
| missing indicator column | when missingness itself is informative | adds columns; compare in a sweep |

### Why `sparse_output=False`?

`OneHotEncoder` defaults to a sparse matrix - memory-smart for thousands of categories, but some downstream code (and human inspection) prefers dense. With 6 + 5 + 3 categories, dense costs nothing and keeps the whole flow DataFrame-shaped.

### The one-way airlock, restated as a table

| Operation | Fitted where? | Applied where? |
|---|---|---|
| median imputation | train fold | val, test, production |
| standard scaling | train fold | val, test, production |
| one-hot vocabulary | train fold | val, test, production |
| cross-validation preprocessing | **each fold's** train slice | that fold's held-out slice |
| production serving | none (loads the artifact) | every request |

Next: [Part 04 - Classification Models and Metrics](./part-04-classification-models-and-metrics.md)
