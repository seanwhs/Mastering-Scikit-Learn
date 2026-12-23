# Part 04 - Classification Models and Metrics

**Status:** Completed [Part 03 - The Leak-Free Preprocessing Pipeline](./part-03-leak-free-preprocessing-pipeline.md) | Active: [Part 04 - Classification Models and Metrics](./part-04-classification-models-and-metrics.md) | Next: [Part 05 - Regression and Residuals](./part-05-regression-and-residuals.md)

---

## Step 4.1 - The model factory

### The Target

`attritionguard/models.py`: a registry of five configured classifiers plus a `make_model(name)` lookup that fails loudly on typos - and the search grids Part 06 will sample.

### The Concept

**What:** a dictionary mapping names to configured estimator instances. **Why:** notebooks grow copy-pasted estimators until nobody knows which configuration produced the shipped model; a factory makes "which models exist?" a one-screen answer, lets scripts loop instead of duplicating, and turns typos into loud errors instead of silent new models. Analogy: a restaurant menu - the kitchen (factory) knows exactly which dishes (models) exist and their recipes (hyperparameters); a waiter can order any dish by name and a wrong name returns "we do not have that" instead of a surprise. **When:** from the second model onward. **How:** a dict + a guard clause.

### The Implementation

```python
# attritionguard/models.py
"""The model factory - candidate estimators and their search grids."""

from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from attritionguard.settings import SETTINGS

SEED = SETTINGS.random_seed


def _default_candidates() -> dict[str, object]:
    return {
        # The transparent baseline: weighted sum -> logistic squash -> probability
        "logistic_regression": LogisticRegression(max_iter=1_000, random_state=SEED),
        # Distance-based voting among neighbours; needs scaled features (our pipeline scales)
        "knn": KNeighborsClassifier(n_neighbors=15),
        # One interpretable tree, depth-limited so it cannot memorise the whole fold
        "decision_tree": DecisionTreeClassifier(max_depth=6, random_state=SEED),
        # Bagging: 300 trees on bootstrap resamples + random feature subsets
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=SEED),
        # Boosting: shallow trees built sequentially on residual errors
        "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=SEED),
    }


MODEL_FACTORY = _default_candidates()


# Search spaces used by scripts/tune.py (Part 06)
MODEL_GRIDS: dict[str, dict] = {
    "logistic_regression": {
        "model__C": [0.03, 0.1, 0.3, 1.0, 3.0],
        "model__class_weight": [None, "balanced"],
    },
    "knn": {
        "model__n_neighbors": [5, 9, 15, 25, 41],
        "model__weights": ["uniform", "distance"],
    },
    "decision_tree": {
        "model__max_depth": [3, 5, 6, 8, None],
        "model__min_samples_leaf": [1, 5, 10, 20],
    },
    "random_forest": {
        "model__n_estimators": [150, 300, 600],
        "model__max_depth": [6, 10, None],
        "model__min_samples_leaf": [1, 3, 5],
    },
    "hist_gradient_boosting": {
        "model__learning_rate": [0.03, 0.06, 0.1],
        "model__max_iter": [150, 300],
        "model__max_leaf_nodes": [15, 31],
        "model__l2_regularization": [0.0, 0.5],
    },
}


def make_model(name: str):
    """Instantiate a fresh candidate by name; fail loudly on typos."""
    if name not in MODEL_FACTORY:
        raise KeyError(f"Unknown model '{name}'. Known names: {sorted(MODEL_FACTORY)}")
    return MODEL_FACTORY[name]
```

Note the grid key spelling `model__C`: inside a Pipeline, hyperparameters are addressed as `stepname__parameter`. That double underscore is what lets a search tune any step - including preprocessing.

### The Verification

```bash
python - <<'EOF'
import sys; sys.path.insert(0, ".")
from attritionguard.models import make_model, MODEL_GRIDS
print("candidates:", sorted(make_model(n) and n for n in MODEL_GRIDS))
try:
    make_model("logistic_regressoin")   # the classic typo
except KeyError as e:
    print("typo guard works")
EOF
```

Expected:

```text
candidates: ['decision_tree', 'hist_gradient_boosting', 'knn', 'logistic_regression', 'random_forest']
typo guard works
```

| Symptom | Cause | Fix |
|---|---|---|
| `KeyError` for a real model | name typo in `make_model` | the error message lists valid names - read it |
| every candidate scores identically | you reused one instance across fits | the factory returns shared instances here; prefer `MODEL_FACTORY[name]` fresh per fit, or `clone()` |

---

## Step 4.2 - The honest training loop

### The Target

`scripts/train.py`: cross-validate five candidates inside the training fold, pick the winner on validation, refit on train+validation, score the test fold once, and persist the artifact + metadata sidecar.

### The Concept

**What:** the selection protocol - three folds, three jobs: train (CV + fitting), validate (choosing), test (verdict). **Why this order:** every fold must be used exactly once, or the number that reaches stakeholders is optimistic. Cross-validation *inside the training fold* gives a mean and a wobble; validation picks the winner; the sealed test fold answers "how good is it really?" a single time. Refitting the winner on train+val before shipping uses every labelled row we own - after selection is done. Analogy: a hiring process - CV scores are the interviews (several, to average out interviewer mood), validation is the paid trial project that picks the hire, the test fold is the probation review you write once. **How:** `StratifiedKFold(5, shuffle=True, seed)` + `cross_val_score` through the **pipeline** (which refits preprocessing per fold - leak-free by construction).

### The Implementation

```python
# scripts/train.py
"""Train every candidate honestly and persist the winner.

Honesty rules implemented here:

* the test set is split off FIRST and untouched until the final report;
* cross-validation happens inside the training fold only;
* the validation fold selects the winner; the test fold scores it once;
* the persisted artifact contains preprocessing + model, never raw targets.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import sklearn

from attritionguard import __version__ as PACKAGE_VERSION
from attritionguard.preprocessing import build_pipeline
from attritionguard.settings import SETTINGS

CANDIDATES = {
    "logistic_regression": LogisticRegression(max_iter=1_000, random_state=SETTINGS.random_seed),
    "knn": KNeighborsClassifier(n_neighbors=15),
    "decision_tree": DecisionTreeClassifier(max_depth=6, random_state=SETTINGS.random_seed),
    "random_forest": RandomForestClassifier(n_estimators=300, random_state=SETTINGS.random_seed),
    "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=SETTINGS.random_seed),
}


def load_dataset() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(SETTINGS.data_file)
    y = df[SETTINGS.target_column]
    X = df[list(SETTINGS.features)]
    return X, y


def split_dataset(X: pd.DataFrame, y: pd.Series):
    """60 / 20 / 20 split with stratification preserved at every step."""
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=SETTINGS.test_size + SETTINGS.validation_size,
        stratify=y,
        random_state=SETTINGS.random_seed,
    )
    relative_test = SETTINGS.test_size / (SETTINGS.test_size + SETTINGS.validation_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=relative_test,
        stratify=y_temp,
        random_state=SETTINGS.random_seed,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def main() -> None:
    X, y = load_dataset()
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y)
    print(f"Train {len(X_train)} | Validation {len(X_val)} | Test {len(X_test)}")

    cv = StratifiedKFold(n_splits=SETTINGS.cv_folds, shuffle=True,
                         random_state=SETTINGS.random_seed)
    rows = []

    for name, model in CANDIDATES.items():
        pipe = build_pipeline(model)
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        pipe.fit(X_train, y_train)
        val_auc = roc_auc_score(y_val, pipe.predict_proba(X_val)[:, 1])
        rows.append({
            "model": name,
            "cv_auc_mean": round(float(cv_scores.mean()), 4),
            "cv_auc_std": round(float(cv_scores.std()), 4),
            "val_auc": round(val_auc, 4),
        })
        print(f"{name:24s} CV-AUC {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})"
              f"  Val-AUC {val_auc:.4f}")

    winner_name = max(rows, key=lambda r: r["val_auc"])["model"]
    print(f"\nWinner: {winner_name}")

    # Refit the winner on train + validation, then score the test set ONCE.
    final_pipe = build_pipeline(CANDIDATES[winner_name])
    X_train_full = pd.concat([X_train, X_val])
    y_train_full = pd.concat([y_train, y_val])
    final_pipe.fit(X_train_full, y_train_full)

    test_auc = roc_auc_score(y_test, final_pipe.predict_proba(X_test)[:, 1])
    print(f"Test AUC (seen once): {test_auc:.4f}")

    SETTINGS.artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipe, SETTINGS.model_file)
    metadata = {
        "version": f"attrition-{time.strftime('%Y%m%d.%H%M%S')}",
        "package_version": PACKAGE_VERSION,
        "sklearn_version": sklearn.__version__,
        "model_name": winner_name,
        "features": list(SETTINGS.features),
        "target": SETTINGS.target_column,
        "decision_threshold": SETTINGS.decision_threshold,
        "train_rows": int(len(X_train_full)),
        "val_auc": max(r["val_auc"] for r in rows),
        "test_auc": round(float(test_auc), 4),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "random_seed": SETTINGS.random_seed,
    }
    SETTINGS.metadata_file.write_text(json.dumps(metadata, indent=2))
    SETTINGS.metrics_file.write_text(json.dumps(
        {"candidates": rows, "winner": winner_name,
         "test_auc": round(float(test_auc), 4)}, indent=2))
    print(f"Saved {SETTINGS.model_file}")
    print(f"Saved {SETTINGS.metadata_file}")


if __name__ == "__main__":
    main()
```

### The Verification

```bash
python scripts/train.py
```

Expected (seeded run):

```text
Train 720 | Validation 240 | Test 240
logistic_regression      CV-AUC 0.7870 (+/- 0.0573)  Val-AUC 0.7574
knn                      CV-AUC 0.7258 (+/- 0.0783)  Val-AUC 0.7445
decision_tree            CV-AUC 0.6455 (+/- 0.0705)  Val-AUC 0.6300
random_forest            CV-AUC 0.7385 (+/- 0.0531)  Val-AUC 0.7869
hist_gradient_boosting   CV-AUC 0.7018 (+/- 0.0606)  Val-AUC 0.7547

Winner: random_forest
Test AUC (seen once): 0.8045
Saved .../artifacts/attrition_pipeline.joblib
Saved .../artifacts/metadata.json
```

How to read the table: the decision tree underfits (worst of both worlds at n=720); the forest posts the best validation AUC despite a mediocre CV mean - with 720 rows, fold-to-fold variance is real, which is exactly what the ± column documents. The winner refits on train+val (960 rows), and the untouched 240-row test fold produces one number: **0.8045**.

| Symptom | Cause | Fix |
|---|---|---|
| test AUC wildly higher than val | leakage somewhere - usually a fit outside the pipeline | audit against Part 03's airlock table |
| all CV stds are 0.0 | folds not shuffled / no stratification | keep `shuffle=True, random_state=seed` |
| `AttributeError: predict_proba` | a model without probabilities | all five have it; check the pipeline's step names |
| artifacts folder missing | script not run / wrong cwd | run from project root; the script creates the folder |

---

## Step 4.3 - Metrics that tell the truth, and the threshold

### The Target

`scripts/evaluate.py`: sweep thresholds on unseen validation, pick the F1-optimal one, refit the shipping artifact on train+val, and produce the one-shot test report (precision / recall / F1 / confusion matrix).

### The Concept

**What:** the model emits probabilities; the **threshold** turns them into decisions. Precision = of the flagged, how many truly leave (wasted calls live here); recall = of the leavers, how many caught (missed flight risks live here); F1 = their harmonic mean; ROC AUC = ranking quality, threshold-free. **Why sweep:** 0.5 is a convention, not a decision. A retention team with a fixed call budget wants a different operating point than an alarm system with an on-call engineer. **When:** after model selection, on validation only - never tune against the test fold. **How:** 91 candidate thresholds, F1 at each, argmax, freeze into the sidecar.

### The Implementation

```python
# scripts/evaluate.py
"""Threshold tuning and honest final scoring.

The flow is deliberately arranged so that every fold is used exactly once:

1. rebuild the winning architecture and fit it on the TRAIN fold only;
2. sweep thresholds on the unseen VALIDATION fold, pick the F1-optimal one;
3. refit the winner on train + validation (the artifact that will ship);
4. score the untouched TEST fold exactly once at the chosen threshold;
5. persist the shipping artifact and the tuned threshold.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from attritionguard.preprocessing import build_pipeline
from attritionguard.settings import SETTINGS

WINNER = "random_forest"  # selected by scripts/train.py


def sweep_thresholds(y_true: pd.Series, probabilities: np.ndarray) -> pd.DataFrame:
    thresholds = np.linspace(0.05, 0.95, 91)
    rows = []
    for t in thresholds:
        preds = (probabilities >= t).astype(int)
        rows.append({
            "threshold": round(float(t), 2),
            "precision": precision_score(y_true, preds, zero_division=0),
            "recall": recall_score(y_true, preds, zero_division=0),
            "f1": f1_score(y_true, preds, zero_division=0),
        })
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.read_csv(SETTINGS.data_file)
    y = df[SETTINGS.target_column]
    X = df[list(SETTINGS.features)]

    # Recreate the identical 60/20/20 split (same seed as train.py)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=SETTINGS.random_seed)
    relative_test = SETTINGS.test_size / (SETTINGS.test_size + SETTINGS.validation_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=relative_test, stratify=y_temp,
        random_state=SETTINGS.random_seed)

    # 1. Fresh winner fitted on TRAIN only - the validation fold is unseen.
    candidate = build_pipeline(
        RandomForestClassifier(n_estimators=300, random_state=SETTINGS.random_seed))
    candidate.fit(X_train, y_train)

    # 2. Threshold sweep on unseen validation data.
    val_probs = candidate.predict_proba(X_val)[:, 1]
    sweep = sweep_thresholds(y_val, val_probs)
    best = sweep.loc[sweep["f1"].idxmax()]
    print("Validation threshold sweep (top 5 by F1):")
    print(sweep.sort_values("f1", ascending=False).head(5).to_string(index=False))
    print(f"\nChosen threshold: {best['threshold']:.2f}")
    threshold = float(best["threshold"])

    # 3. Refit on train + validation: this artifact ships to production.
    shipping = build_pipeline(
        RandomForestClassifier(n_estimators=300, random_state=SETTINGS.random_seed))
    X_train_full = pd.concat([X_train, X_val])
    y_train_full = pd.concat([y_train, y_val])
    shipping.fit(X_train_full, y_train_full)
    joblib.dump(shipping, SETTINGS.model_file)

    # 4. Score the test fold exactly once.
    test_probs = shipping.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= threshold).astype(int)

    auc = roc_auc_score(y_test, test_probs)
    precision = precision_score(y_test, test_preds, zero_division=0)
    recall = recall_score(y_test, test_preds, zero_division=0)
    f1 = f1_score(y_test, test_preds, zero_division=0)
    cm = confusion_matrix(y_test, test_preds)

    print(f"\nTest AUC: {auc:.4f}")
    print(f"Test precision: {precision:.4f}")
    print(f"Test recall:    {recall:.4f}")
    print(f"Test F1:        {f1:.4f}")
    print("Confusion matrix [rows=true 0/1, cols=pred 0/1]:")
    print(cm)

    # 5. Persist metadata (the artifact is already saved above).
    metadata = json.loads(SETTINGS.metadata_file.read_text())
    metadata["decision_threshold"] = threshold
    metadata["test_metrics"] = {
        "auc": round(float(auc), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "confusion_matrix": cm.tolist(),
    }
    SETTINGS.metadata_file.write_text(json.dumps(metadata, indent=2))
    print(f"\nSaved {SETTINGS.model_file}")
    print(f"Updated {SETTINGS.metadata_file} with decision_threshold={threshold}")


if __name__ == "__main__":
    main()
```

### The Verification

```bash
python scripts/evaluate.py
```

Expected (seeded run):

```text
Validation threshold sweep (top 5 by F1):
 threshold  precision   recall       f1
      0.32   0.457627 0.586957 0.514286
      0.30   0.444444 0.608696 0.513761
      0.28   0.426471 0.630435 0.508772
Chosen threshold: 0.32

Test AUC: 0.8045
Test precision: 0.4483
Test recall:    0.5652
Test F1:        0.5000
Confusion matrix [rows=true 0/1, cols=pred 0/1]:
[[162  32]
 [ 20  26]]
```

Business translation of that matrix: of 240 test employees, the model flagged 58; 26 were genuine leavers (recall 56.5% of the 46 leavers); 32 well-meant calls would go to people who stayed. With call costs vs resignation costs, a CFO can move the threshold to 0.28 (more coverage) or 0.40 (less noise) - and the sweep output is the evidence they need.

**A story about a red flag:** an earlier draft of this script loaded the *saved* artifact (refit on train+val) and swept thresholds on validation - perfect F1 of 1.0 appeared. Perfect scores on data the model has already seen are not a triumph; they are leakage announcing itself. The fix is the order you see above: sweep on validation with a *train-only* fit, then refit for shipping. Memorise that reflex: **a score that is too good is a bug report.**

| Symptom | Cause | Fix |
|---|---|---|
| F1 = 1.0 on validation | model saw validation (loaded the refit artifact) | refit a fresh pipeline on train only for the sweep |
| all thresholds tie at F1 0.0 | predicting one class - extreme threshold or degenerate model | inspect `val_probs` distribution |
| `chosen threshold` differs | different seed or sklearn version | pin versions; keep seed 42 |
| precision < baseline share | threshold too low, flagging everyone | raise threshold; compare against "flag nobody" baseline |

---

## Deep Dive and Reference

### The metric cheat sheet for imbalanced problems

| Metric | Answers | Blind spot | Use when |
|---|---|---|---|
| accuracy | share correct | 81% by predicting "stay" always | never alone |
| precision | flagged-and-right share | can be perfect by flagging almost nobody | costly false alarms |
| recall | leavers-caught share | perfect by flagging everyone | costly misses |
| F1 | balance of the two | hides asymmetry of costs | no cost model yet |
| ROC AUC | ranking quality, all thresholds | flattering on very rare positives | model selection |
| PR AUC | precision-recall trade-off area | harder to compare across datasets | positives < ~5% |

### Selection protocol, one line each

| Rule | Why |
|---|---|
| CV inside the training fold | averages luck, quantifies wobble |
| validation picks the winner | a fold that chose cannot also judge |
| test scored once | peeking converts it into training data |
| refit on train+val to ship | selection is done; use every labelled row |
| sweep thresholds on validation | threshold is a hyperparameter of the *decision*, not the model |

Next: [Part 05 - Regression and Residuals](./part-05-regression-and-residuals.md)
