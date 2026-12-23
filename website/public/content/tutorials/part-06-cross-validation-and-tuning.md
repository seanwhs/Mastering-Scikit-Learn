# Part 06 - Cross-Validation and Tuning

**Status:** Completed [Part 05 - Regression and Residuals](./part-05-regression-and-residuals.md) | Active: [Part 06 - Cross-Validation and Tuning](./part-06-cross-validation-and-tuning.md) | Next: [Part 07 - Ensembles and Boosting](./part-07-ensembles-and-boosting.md)

---

## Step 6.1 - Why one split lies, and how k-fold fixes it

### The Target

Understand (and demonstrate) fold variance: re-run a single split with different seeds and watch the validation AUC move - then average the luck away with `StratifiedKFold`.

### The Concept

**What:** k-fold CV carves the training set into k equal parts, trains on k-1 and validates on the held-out part, k times; the mean (and std) of the k scores is the model's grade. `StratifiedKFold` preserves the 19.1% positive rate in every fold. **Why:** a single 240-row validation score has a confidence interval wide enough to drive decisions through: the random forest's 0.7869 could be 0.75 on a luckier draw. Deciding on one draw invites the *winner's curse* - the luckiest model wins and its luck does not transfer. CV also squeezes value from small datasets (every row trains and validates, in different fits). **When:** always for selection and tuning; never for the final report (the sealed test fold owns that). **How:** `shuffle=True` first (so fold membership is not CSV-order), then stratify, then seed - reproducible folds.

### The Implementation

```python
# scripts/split_variance_demo.py - watch a single split lie
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from attritionguard.preprocessing import build_pipeline
from attritionguard.settings import SETTINGS


def main() -> None:
    df = pd.read_csv(SETTINGS.data_file)
    y = df[SETTINGS.target_column]
    X = df[list(SETTINGS.features)]

    print("single split, different seeds - same model, same data:")
    for seed in (1, 7, 42, 99, 1234):
        X_tr, X_tmp, y_tr, y_tmp = train_test_split(
            X, y, test_size=0.4, stratify=y, random_state=seed)
        X_val, _, y_val, _ = train_test_split(
            X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=seed)
        pipe = build_pipeline(RandomForestClassifier(n_estimators=300, random_state=seed))
        pipe.fit(X_tr, y_tr)
        auc = roc_auc_score(y_val, pipe.predict_proba(X_val)[:, 1])
        print(f"  seed {seed:>4}: val AUC {auc:.4f}")

    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    pipe = build_pipeline(RandomForestClassifier(n_estimators=300, random_state=42))
    scores = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc")
    print(f"\n5-fold CV on one training set: {scores.mean():.4f} +/- {scores.std():.4f}")


if __name__ == "__main__":
    main()
```

### The Verification

```bash
python scripts/split_variance_demo.py
```

Expected (shape - exact numbers may differ slightly by seed):

```text
single split, different seeds - same model, same data:
  seed    1: val AUC 0.7729
  seed    7: val AUC 0.8042
  seed   42: val AUC 0.7869
  seed   99: val AUC 0.7917
  seed 1234: val AUC 0.7715

5-fold CV on one training set: 0.7385 +/- 0.0531
```

The spread across seeds (~0.03-0.05) is *the lie*: pick one seed and your model's grade changes. The CV mean with its ± is the honest grade card.

| Symptom | Cause | Fix |
|---|---|---|
| CV std = 0 | folds identical / not shuffled | keep `shuffle=True` |
| CV much faster than expected | `n_jobs=-1` missing (or data tiny) | it is tiny here - fine |
| val AUC above 0.95 | leakage - audit the airlock | Part 03 table, line by line |

---

## Step 6.2 - Grid search vs randomized search

### The Target

`scripts/tune.py`: an exhaustive grid over logistic regression's C and class weights, a budgeted randomized search over the forest's three knobs - and the fit-count arithmetic for both.

### The Concept

**What:** `GridSearchCV` tries every combination; `RandomizedSearchCV` samples a fixed budget (`n_iter`) from the space. **Why randomized usually wins:** with 3 hyperparameters x 3 values each, a grid costs 27 fits whether or not 24 of them matter; 12 random samples already cover the space usefully, and extra budget can go where it counts (the sensitive knob) instead of into the combinatorial product. Analogy: grid search is mowing the whole lawn; randomized search is spot-mowing where the grass actually grows. **When:** grids for 1-2 sensitive knobs; randomized whenever the space exceeds ~20 combos. **How:** `model__param` addressing through the pipeline; `cv=StratifiedKFold(5)`; `refit=False` here because `train.py` owns the final refit; `n_jobs=-1` to use all cores.

### The Implementation

```python
# scripts/tune.py
"""Hyperparameter search demo: GridSearchCV vs RandomizedSearchCV."""

from __future__ import annotations

import sys
import time
from pathlib import Path

from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV, StratifiedKFold, train_test_split,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from attritionguard.models import MODEL_FACTORY, MODEL_GRIDS
from attritionguard.preprocessing import build_pipeline
from attritionguard.settings import SETTINGS


def main() -> None:
    df = pd.read_csv(SETTINGS.data_file)
    y = df[SETTINGS.target_column]
    X = df[list(SETTINGS.features)]
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=SETTINGS.random_seed
    )
    cv = StratifiedKFold(n_splits=SETTINGS.cv_folds, shuffle=True,
                         random_state=SETTINGS.random_seed)

    # -- Grid search: exhaustive over a small, hand-picked grid ---------
    pipe = build_pipeline(MODEL_FACTORY["logistic_regression"])
    grid = MODEL_GRIDS["logistic_regression"]
    t0 = time.time()
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc", n_jobs=-1, refit=False)
    gs.fit(X_train, y_train)
    elapsed_grid = time.time() - t0
    n_grid_fits = len(gs.cv_results_["params"]) * SETTINGS.cv_folds
    print(f"GridSearchCV: {len(gs.cv_results_['params'])} combos x {SETTINGS.cv_folds} folds"
          f" = {n_grid_fits} fits in {elapsed_grid:.1f}s")
    print(f"  best CV AUC: {gs.best_score_:.4f}  params: {gs.best_params_}")

    # -- Randomized search: 20 samples from the forest grid -------------
    pipe = build_pipeline(MODEL_FACTORY["random_forest"])
    grid = MODEL_GRIDS["random_forest"]
    t0 = time.time()
    rs = RandomizedSearchCV(
        pipe, grid, n_iter=20, cv=cv, scoring="roc_auc",
        n_jobs=-1, random_state=SETTINGS.random_seed, refit=False,
    )
    rs.fit(X_train, y_train)
    elapsed_rand = time.time() - t0
    n_rand_fits = 20 * SETTINGS.cv_folds
    print(f"RandomizedSearchCV: 20 samples x {SETTINGS.cv_folds} folds"
          f" = {n_rand_fits} fits in {elapsed_rand:.1f}s")
    print(f"  best CV AUC: {rs.best_score_:.4f}  params: {rs.best_params_}")


if __name__ == "__main__":
    main()
```

### The Verification

```bash
python scripts/tune.py
```

Expected (seeded run):

```text
GridSearchCV: 10 combos x 5 folds = 50 fits in 1.6s
  best CV AUC: 0.7987  params: {'model__C': 0.03, 'model__class_weight': None}
RandomizedSearchCV: 20 samples x 5 folds = 100 fits in 23.3s
  best CV AUC: 0.7700  params: {'model__n_estimators': 600, 'model__min_samples_leaf': 3, 'model__max_depth': 6}
```

Read the forest's winning point: `max_depth=6` and `min_samples_leaf=3` - the *regularised* corner. The forest wants discipline at this data size, exactly the bias-variance story from the books.

| Symptom | Cause | Fix |
|---|---|---|
| `Parameter grid is empty` | dict keys wrong | keys must match `stepname__param` exactly |
| search takes hours | forest x grid explosion on real data | switch to `RandomizedSearchCV` with a budget |
| best params at grid edge | boundary optimum | widen that dimension - the optimum is outside your grid |

---

## Step 6.3 - The validation curve: one knob, one line

### The Target

A validation curve over logistic regression's C - the "how much precision does this knob deserve?" picture.

### The Concept

**What:** score vs a single hyperparameter's value, everything else fixed. **Why:** the *shape* answers two questions at once - where the optimum sits, and how flat the top is (a plateau means the knob deserves one decimal of attention, not a hero search). **When:** before committing to a big search; after, to explain the chosen value to humans. **How:** loop over `np.logspace(-3, 2, 11)`, `cross_val_score` at each, plot.

### The Implementation

```python
# scripts/validation_curve.py
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from attritionguard.preprocessing import build_pipeline
from attritionguard.settings import SETTINGS


def main() -> None:
    df = pd.read_csv(SETTINGS.data_file)
    y = df[SETTINGS.target_column]
    X = df[list(SETTINGS.features)]
    X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)

    pipe = build_pipeline(LogisticRegression(max_iter=1000, random_state=42))
    cs = np.logspace(-3, 2, 11)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    scores = []
    for c in cs:
        pipe.set_params(model__C=c)
        m = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc").mean()
        scores.append(m)
        print(f"C={c:<8g} CV-AUC {m:.4f}")

    best = cs[int(np.argmax(scores))]
    plt.semilogx(cs, scores, marker="o")
    plt.xlabel("C (inverse regularisation, log scale)")
    plt.ylabel("mean CV ROC AUC")
    plt.title(f"Validation curve - best C={best:g} (AUC {max(scores):.3f})")
    plt.savefig("artifacts/validation_curve.png", dpi=150)
    print(f"best C={best:g}  AUC={max(scores):.4f}")


if __name__ == "__main__":
    main()
```

### The Verification

```bash
python scripts/validation_curve.py
```

Expected (seeded run):

```text
C=0.001    CV-AUC 0.8015
C=0.00316  CV-AUC 0.8012
C=0.01     CV-AUC 0.8007
C=0.0316   CV-AUC 0.7985
C=0.1      CV-AUC 0.7959
C=0.316    CV-AUC 0.7914
C=1        CV-AUC 0.7870
C=3.16     CV-AUC 0.7816
C=10       CV-AUC 0.7771
C=31.6     CV-AUC 0.7721
C=100      CV-AUC 0.7692
best C=0.001  AUC=0.8015
```

The curve decreases monotonically in C - strong regularisation helps this noisy 720-row fold - but the top is a plateau (0.8015 to 0.8007 across two orders of magnitude). That plateau is the answer: C deserves exactly one decimal of attention.

| Symptom | Cause | Fix |
|---|---|---|
| curve flat everywhere | knob has no effect on this data | say so and move on - flat is information |
| noisy zig-zag | too few folds | 5 folds minimum; more data if you have it |
| optimum at the extreme | grid too narrow | widen the range and rerun |

---

## Deep Dive and Reference

### Search strategy decision table

| Situation | Tool | Budget rule |
|---|---|---|
| 1-2 sensitive knobs, small ranges | `GridSearchCV` | exhaustive is fine |
| >= 3 knobs or wide ranges | `RandomizedSearchCV` | n_iter x folds = your compute budget |
| continuous ranges (learning rates) | randomized on log scale | log-uniform beats linear for magnitudes |
| many knobs, big data | successive halving (`HalvingRandomSearchCV`) | kill weak candidates early |
| need honest performance of the *procedure* | nested CV | outer folds x inner search; costs k x |

### The tuning ethics checklist

1. **Every tuning fit must live inside the training fold** - the sealed test fold never participates.
2. **Report the search space**, not only the winner - a reviewer must be able to judge coverage.
3. **Watch for boundary optima** - best value at the grid edge means the grid was wrong.
4. **Quote the plateau, not just the peak** - "C anywhere in [0.001, 0.01] ties" is a finding.
5. **Budget in fits, not seconds** - fits are portable across machines; seconds are not.

Next: [Part 07 - Ensembles and Boosting](./part-07-ensembles-and-boosting.md)
