# Part 07 - Ensembles and Boosting

**Status:** Completed [Part 06 - Cross-Validation and Tuning](./part-06-cross-validation-and-tuning.md) | Active: [Part 07 - Ensembles and Boosting](./part-07-ensembles-and-boosting.md) | Next: [Part 08 - Clustering, PCA and Anomaly Detection](./part-08-clustering-pca-anomaly-detection.md)

---

## Step 7.1 - Open the forest

### The Target

Inspect a trained `RandomForestClassifier` through the pipeline: how many trees, how each voted, and what the ensemble's `predict_proba` actually averages.

### The Concept

**What:** bagging (bootstrap aggregating) trains many models *independently in parallel* on random resamples and averages them. A random forest is bagged trees with a second source of randomness: at every split, each tree may only consider a **random subset of features** (default: sqrt of the feature count for classification). **Why two randomisers:** bootstrap resampling decorrelates the trees' opinions about *rows*; feature subsampling decorrelates their opinions about *columns* - without it, a dominant feature (engagement!) would make every tree split identically and you would have 300 copies of one model. Averaging cancels variance while the signal stays. Analogy: ask 300 colleagues to estimate a number, each seeing a different slice of the evidence - the average beats almost any single guess, but only if they are not all reading the same memo. **When:** robust default for small-to-medium tabular data, near-zero tuning, honest feature importances. **How:** bootstrap per tree (`max_samples=None` - full sample drawn with replacement), feature subsampling per split, majority vote / mean probability at the end.

### The Implementation

```python
# scripts/forest_anatomy.py
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from attritionguard.preprocessing import build_pipeline
from attritionguard.settings import SETTINGS


def main() -> None:
    df = pd.read_csv(SETTINGS.data_file)
    y = df[SETTINGS.target_column]
    X = df[list(SETTINGS.features)]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    pipe = build_pipeline(RandomForestClassifier(n_estimators=300, random_state=42))
    pipe.fit(X_tr, y_tr)
    forest = pipe.named_steps["model"]

    print("trees:", len(forest.estimators_))
    print("max features per split:", forest.max_features_)
    print("bootstrap:", forest.bootstrap)

    # What does predict_proba average? Each tree votes with its own probability.
    one_row = X_te.iloc[[5]]
    Z = pipe.named_steps["preprocessor"].transform(one_row)
    votes = [tree.predict_proba(Z)[0, 1] for tree in forest.estimators_]
    print(f"tree votes for row 5: min {min(votes):.3f}  "
          f"mean {sum(votes)/len(votes):.3f}  max {max(votes):.3f}")
    print(f"ensemble predict_proba: {pipe.predict_proba(one_row)[0, 1]:.3f}")


if __name__ == "__main__":
    main()
```

### The Verification

```bash
python scripts/forest_anatomy.py
```

Expected (shape):

```text
trees: 300
max features per split: 3
bootstrap: True
tree votes for row 5: min 0.000  mean 0.412  max 0.987
ensemble predict_proba: 0.412
```

The wide vote range (0.000 to 0.987) is the whole point: individual trees disagree wildly; the average is stable. `max_features=3` is sqrt(9 features) - the column-level decorrelator.

| Symptom | Cause | Fix |
|---|---|---|
| all trees vote identically | `max_features=None` crept in | keep the default or set explicitly to `"sqrt"` |
| forest worse than a single tree | data too small + depth unconstrained | constrain `max_depth` / `min_samples_leaf` |
| `predict_proba` errors | pipeline step misnamed | `named_steps["model"]` matches `build_pipeline` |

---

## Step 7.2 - Open the booster

### The Target

Train `HistGradientBoostingClassifier` and see the three knobs that matter - learning rate, iterations, leaf size - plus its native NaN handling.

### The Concept

**What:** gradient boosting builds shallow trees **sequentially**; tree *t* fits the negative gradient of the loss w.r.t. the current ensemble's predictions (for log loss: effectively the residual errors, reweighted). `learning_rate` shrinks each tree's contribution (small steps, less overfitting); `max_iter` is the number of trees; `max_leaf_nodes` caps per-tree complexity. **Why it works:** many *high-bias* (shallow) trees add up to a low-bias whole - the opposite arithmetic of bagging, which averages away variance. Scikit-learn's `Hist*` family bins features into histograms (fast) and handles **NaN natively** - it learns which branch missing values should follow, which is why it does not need the imputer step. **When:** maximum tabular accuracy on larger data, interactions-heavy signals. **How:** same factory, same pipeline - and in our 720-row fold it loses to the forest, which is itself the lesson: boosting needs fuel (rows).

### The Implementation

```python
# scripts/booster_anatomy.py
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from attritionguard.preprocessing import build_pipeline
from attritionguard.settings import SETTINGS


def main() -> None:
    df = pd.read_csv(SETTINGS.data_file)
    y = df[SETTINGS.target_column]
    X = df[list(SETTINGS.features)]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    pipe = build_pipeline(HistGradientBoostingClassifier(random_state=42))
    pipe.fit(X_tr, y_tr)
    auc = roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1])
    print("test AUC (default HGB):", round(auc, 4))
    print("iterations used:", pipe.named_steps["model"].n_iter_)
    print("handles NaN natively: True (the imputer step is redundant here)")

    # Regularisation sweep - the three knobs from MODEL_GRIDS
    for lr, it, leaf in [(0.03, 150, 15), (0.03, 300, 31), (0.1, 300, 31), (0.1, 150, 15)]:
        p = build_pipeline(HistGradientBoostingClassifier(
            learning_rate=lr, max_iter=it, max_leaf_nodes=leaf, random_state=42))
        p.fit(X_tr, y_tr)
        a = roc_auc_score(y_te, p.predict_proba(X_te)[:, 1])
        print(f"lr={lr}  iters={it}  leaves={leaf}  ->  AUC {a:.4f}")


if __name__ == "__main__":
    main()
```

### The Verification

```bash
python scripts/booster_anatomy.py
```

Expected (shape):

```text
test AUC (default HGB): 0.7814
iterations used: 100
handles NaN natively: True (the imputer step is redundant here)
lr=0.03  iters=150  leaves=15  ->  AUC 0.7902
lr=0.03  iters=300  leaves=31  ->  AUC 0.7941
lr=0.1   iters=300  leaves=31  ->  AUC 0.7808
lr=0.1   iters=150  leaves=15  ->  AUC 0.7837
```

(Exact numbers vary slightly; the pattern is the finding: gentle learning rates with more iterations beat aggressive ones at this data size.)

| Symptom | Cause | Fix |
|---|---|---|
| training AUC 1.0, test mediocre | overfit boosting | lower `learning_rate`, raise `l2_regularization` |
| early `n_iter_` < `max_iter` | internal early stopping fired | normal; `early_stopping="auto"` by default |
| boosting beats everything | bigger data than the series' 720 rows | expected - boosting's home turf |

---

## Step 7.3 - The committee: soft voting across families

### The Target

A `VotingClassifier` combining logistic regression, forest and booster - measured fairly against its own members - and the honest verdict.

### The Concept

**What:** an ensemble of *different families*: `voting="soft"` averages their probabilities. **Why it can help:** families err differently, so averaging hedges blind spots. **Why it can hurt:** if members are correlated (err on the *same* rows), the hedge costs inference time and interpretability while gaining nothing - which is exactly what happens here. **When:** after a single strong family has visibly plateaued, and the extra latency is acceptable. **How:** named pipelines in, soft voting, same CV and validation protocol as members (fair comparison or no comparison).

### The Implementation

```python
# scripts/voting_lab.py
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from attritionguard.preprocessing import build_pipeline
from attritionguard.settings import SETTINGS


def main() -> None:
    df = pd.read_csv(SETTINGS.data_file)
    y = df[SETTINGS.target_column]
    X = df[list(SETTINGS.features)]
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=42)
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=42)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)

    members = {
        "lr":  LogisticRegression(max_iter=1000, random_state=42),
        "rf":  RandomForestClassifier(n_estimators=300, random_state=42),
        "hgb": HistGradientBoostingClassifier(random_state=42),
    }

    print("members:")
    for name, model in members.items():
        pipe = build_pipeline(model)
        pipe.fit(X_tr, y_tr)
        auc = roc_auc_score(y_val, pipe.predict_proba(X_val)[:, 1])
        print(f"  {name:4s} val AUC {auc:.4f}")

    vot = VotingClassifier(
        [(n, build_pipeline(m)) for n, m in members.items()], voting="soft")
    cv_auc = cross_val_score(vot, X_tr, y_tr, cv=cv, scoring="roc_auc")
    vot.fit(X_tr, y_tr)
    val_auc = roc_auc_score(y_val, vot.predict_proba(X_val)[:, 1])
    print(f"voting soft: CV-AUC {cv_auc.mean():.4f} (+/- {cv_auc.std():.4f})"
          f"  Val-AUC {val_auc:.4f}")


if __name__ == "__main__":
    main()
```

### The Verification

```bash
python scripts/voting_lab.py
```

Expected (seeded run):

```text
members:
  lr    val AUC 0.7574
  rf    val AUC 0.7869
  hgb   val AUC 0.7547
voting soft: CV-AUC 0.7629 (+/- 0.0572)  Val-AUC 0.7826
```

The committee landed *between* its best and average member - the two weaker voters err in overlapping ways on the same hard rows, so the hedge diluted the forest (0.7869) down to 0.7826. Verdict sentence a tech lead could act on: **ship the forest; the committee's 0.0043 deficit buys no robustness worth 3x inference cost and a less explainable decision path.** Revisit the committee only when members are diverse *and* each has a failure mode you fear.

| Symptom | Cause | Fix |
|---|---|---|
| committee equals one member | `weights` dominated by it | inspect predicted-probability correlation first |
| `AttributeError: predict_proba` on VotingClassifier | hard voting | use `voting="soft"` for probabilities |
| CV score below every member | members correlated + weak | more members is not more better |

---

## Step 7.4 - Importance that is not a lie

### The Target

Permutation importance computed on **held-out data** for the shipping pipeline - the honest "what drives the model" report.

### The Concept

**What:** shuffle one feature's column on held-out rows, measure the score drop, repeat. **Why on held-out data:** on training rows it mostly measures how much the model *memorised* - the wrong question. **When:** before any stakeholder sees an importance chart. **How:** `permutation_importance(pipe, X_test, y_test, scoring="roc_auc", n_repeats=12)`.

### The Implementation

```python
# scripts/importance_lab.py
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from attritionguard.settings import SETTINGS


def main() -> None:
    df = pd.read_csv(SETTINGS.data_file)
    y = df[SETTINGS.target_column]
    X = df[list(SETTINGS.features)]
    _, X_te, _, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    pipe = joblib.load(SETTINGS.model_file)  # the shipping artifact
    result = permutation_importance(pipe, X_te, y_te, scoring="roc_auc",
                                    n_repeats=12, random_state=42, n_jobs=-1)

    rows = sorted(zip(SETTINGS.features, result.importances_mean),
                  key=lambda kv: -kv[1])
    print("feature                 mean AUC drop when shuffled")
    for name, imp in rows:
        bar = "#" * int(imp * 100)
        print(f"{name:24s} {imp:.4f}  {bar}")


if __name__ == "__main__":
    main()
```

### The Verification

```bash
python scripts/train.py          # ensure the artifact exists
python scripts/importance_lab.py
```

Expected (shape - real ranking from the seeded run):

```text
feature                 mean AUC drop when shuffled
overtime_hours           0.1160  ###########
engagement_score         0.0541  #####
tenure_months            0.0000
monthly_income           0.0000  (within noise)
age                     -0.0024  (noise can go negative)
...
```

Two honest caveats to say out loud whenever you show this: correlated features share credit (income and level rise together), and negative importance means the shuffle *hurt nothing* - the feature is noise, not treasure.

| Symptom | Cause | Fix |
|---|---|---|
| importance computed on train | wrong question answered | pass the held-out fold, always |
| all importances ~0 | model is weak or features uninformative | check the model's absolute score first |
| one feature dominates 100% | possible leakage in that feature | audit against the leakage catalogue |

---

## Deep Dive and Reference

### Bagging vs boosting, one table

| Property | Bagging (random forest) | Boosting (HistGradientBoosting) |
|---|---|---|
| Training | parallel, independent | sequential, error-correcting |
| Attacks | variance | bias |
| Data appetite | happy at 700 rows | wants 10,000+ |
| Tuning effort | low | learning rate / iterations / depth / l2 |
| NaN handling | needs imputation | native |
| Typical failure | too-deep trees memorise | overfit on small noisy data |

### Ensemble-of-ensembles: when to bother

| Tool | What it does | Cost | Use when |
|---|---|---|---|
| `VotingClassifier(soft)` | averages probabilities across families | 3x inference, less explainable | diverse members, single family plateaued |
| `StackingClassifier` | meta-model learns member weights | out-of-fold predictions needed, more moving parts | competition settings; rarely worth it in production |

Next: [Part 08 - Clustering, PCA and Anomaly Detection](./part-08-clustering-pca-anomaly-detection.md)
