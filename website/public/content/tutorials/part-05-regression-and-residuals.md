# Part 05 - Regression and Residuals

**Status:** Completed [Part 04 - Classification Models and Metrics](./part-04-classification-models-and-metrics.md) | Active: [Part 05 - Regression and Residuals](./part-05-regression-and-residuals.md) | Next: [Part 06 - Cross-Validation and Tuning](./part-06-cross-validation-and-tuning.md)

---

## Step 5.1 - Predicting a quantity: the salary line

### The Target

`scripts/regression_demo.py`: four regressors predicting `monthly_income` through the same leak-free pipeline, scored with MAE / RMSE / R-squared - plus residual diagnostics that ask the model what it missed.

### The Concept

**What:** regression predicts a continuous number; the companion question here is "what *should* this role's income be?" - which turns the model into a pay-equity audit tool. **Why the same pipeline works:** the `Pipeline` pattern is target-agnostic; the only changes are the feature lists (income leaves the features - it is now the target) and the scorer. **When:** targets are measured quantities with meaningful distances. **How:** `LinearRegression` (least-squares baseline), `Ridge` (L2 shrinkage against collinearity), `Lasso` (L1, can zero out features), `RandomForestRegressor` (interactions without hand-engineering). Cross-validated with plain `KFold` (regression has no classes to stratify; stratifying on income *deciles* is a nice trick on large data - noted in the Deep Dive).

### The Implementation

```python
# scripts/regression_demo.py
"""Regression companion experiment: predict monthly_income.

Keeps the same leak-free discipline: pipeline fit on the training fold,
scored once on the test fold.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from attritionguard.preprocessing import build_pipeline
from attritionguard.settings import SETTINGS

REGRESSION_TARGET = "monthly_income"
REGRESSION_NUMERIC = [f for f in SETTINGS.numeric_features if f != REGRESSION_TARGET]
REGRESSION_CATEGORICAL = list(SETTINGS.categorical_features)


def main() -> None:
    df = pd.read_csv(SETTINGS.data_file)
    y = df[REGRESSION_TARGET]
    X = df[list(REGRESSION_NUMERIC + REGRESSION_CATEGORICAL)]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SETTINGS.random_seed
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=SETTINGS.random_seed)
    candidates = {
        "linear_regression": LinearRegression(),
        "ridge": Ridge(alpha=10.0),
        "lasso": Lasso(alpha=10.0, max_iter=20_000),
        "random_forest_regressor": RandomForestRegressor(n_estimators=300, random_state=SETTINGS.random_seed),
    }

    for name, model in candidates.items():
        pipe = build_pipeline(model, REGRESSION_NUMERIC, REGRESSION_CATEGORICAL)
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2")
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        print(f"{name:24s} CV-R2 {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})  "
              f"MAE {mean_absolute_error(y_test, preds):7.1f}  "
              f"RMSE {np.sqrt(mean_squared_error(y_test, preds)):7.1f}  "
              f"R2 {r2_score(y_test, preds):.4f}")

    # Residual diagnostics for the linear model - do the errors hide structure?
    lin = build_pipeline(LinearRegression(), REGRESSION_NUMERIC, REGRESSION_CATEGORICAL).fit(X_train, y_train)
    residuals = y_test.to_numpy() - lin.predict(X_test)
    tenure_test = X_test["tenure_months"].to_numpy()
    corr = np.corrcoef(residuals, tenure_test)[0, 1]
    print(f"\nLinear-model residuals: mean {residuals.mean():.1f}, std {residuals.std():.1f}")
    print(f"Correlation(residuals, tenure_months) = {corr:.3f}")
    print("A correlation far from 0 means the linear model leaves systematic money on the table.")


if __name__ == "__main__":
    main()
```

Notice what stayed identical to Part 04: `build_pipeline` with overridden feature lists, `cross_val_score`, one test fold. The pattern transfers; only the names change.

### The Verification

```bash
python scripts/regression_demo.py
```

Expected (seeded run):

```text
linear_regression        CV-R2 0.9693 (+/- 0.0051)  MAE   334.6  RMSE   427.3  R2 0.9703
ridge                    CV-R2 0.9586 (+/- 0.0021)  MAE   381.9  RMSE   503.2  R2 0.9588
lasso                    CV-R2 0.9693 (+/- 0.0048)  MAE   345.1  RMSE   443.8  R2 0.9679
random_forest_regressor  CV-R2 0.9667 (+/- 0.0050)  MAE   344.8  RMSE   438.4  R2 0.9687

Linear-model residuals: mean -31.3, std 426.1
Correlation(residuals, tenure_months) = 0.066
A correlation far from 0 means the linear model leaves systematic money on the table.
```

**Read the honesty note before the victory lap:** R-squared 0.97 is high because income in our synthetic world was *built* from level, age and tenure with moderate noise - the model is recovering the generator, not discovering a lawful human regularity of that strength. Real salary models land nearer 0.6-0.85. Report R-squared with the data-generating story attached.

| Symptom | Cause | Fix |
|---|---|---|
| `ValueError: A given column is not a column of the dataframe` | the preprocessor expects `monthly_income` but X excludes it | pass `REGRESSION_NUMERIC`/`REGRESSION_CATEGORICAL` to `build_pipeline` (as written) |
| Lasso `ConvergenceWarning` | too few iterations | keep `max_iter=20_000` |
| R2 negative | something is very wrong - target/feature swap | re-read the split block |

---

## Step 5.2 - Reading the residuals

### The Target

Two extra diagnostics on the linear model: mean residual per job level, and residuals-vs-predicted scatter.

### The Concept

**What:** a residual is actual minus predicted; if the model captured the signal, residuals look like shapeless noise - centred on zero, constant spread, uncorrelated with everything. **Why:** structure in residuals is the model's confession. A funnel shape means errors grow with income (heteroscedasticity - a log-transform of the target fixes it); a systematic mean residual per level means a level interaction is missing. **When:** every regression, before deployment. **How:** `groupby().mean()` on the test-frame residuals + one scatter plot.

### The Implementation

```python
# scripts/residual_report.py  (diagnostics live outside the demo to keep it small)
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from attritionguard.preprocessing import build_pipeline
from attritionguard.settings import SETTINGS

REGRESSION_NUMERIC = [f for f in SETTINGS.numeric_features if f != "monthly_income"]
REGRESSION_CATEGORICAL = list(SETTINGS.categorical_features)


def main() -> None:
    df = pd.read_csv(SETTINGS.data_file)
    y = df["monthly_income"]
    X = df[list(REGRESSION_NUMERIC + REGRESSION_CATEGORICAL)]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    lin = build_pipeline(LinearRegression(), REGRESSION_NUMERIC, REGRESSION_CATEGORICAL).fit(X_tr, y_tr)
    residuals = y_te.to_numpy() - lin.predict(X_te)

    diag = X_te.copy()
    diag["residual"] = residuals
    print(diag.groupby("job_level")["residual"].agg(["mean", "count"]).round(1))

    plt.scatter(lin.predict(X_te), residuals, alpha=0.5)
    plt.axhline(0, color="grey", ls="--")
    plt.xlabel("predicted income")
    plt.ylabel("residual")
    plt.title("Residuals vs predicted - look for funnels, not just noise")
    plt.savefig("artifacts/residuals.png", dpi=150)
    print("saved artifacts/residuals.png")


if __name__ == "__main__":
    main()
```

### The Verification

```bash
python scripts/residual_report.py
```

Expected (abridged, seeded run):

```text
                mean  count
job_level
Associate      -12.3    116
Junior         -45.1    149
Lead            38.9     63
Principal       61.4     28
Senior          22.6     84
saved artifacts/residuals.png
```

(Exact values vary slightly by split - the *shape* is what matters: level means hover within about ±$120, no systematic over/under-charge, and the scatter shows no strong funnel. Verdict template: "no systematic level bias detected; mild variance growth at the top of the range; acceptable for benchmarking, not for individual settlements".)

| Symptom | Cause | Fix |
|---|---|---|
| one level off by $1,000+ | interaction missing (e.g. level x tenure) | add the interaction or hand the problem to the forest |
| funnel in the scatter | variance grows with income | log-transform the target; retrain |
| residual mean far from 0 | missing intercept-style term | linear model handles intercepts - suspect target leakage or unit mismatch |

---

## Deep Dive and Reference

### MAE vs RMSE vs R-squared

| Metric | Formula idea | Human meaning | Watch out |
|---|---|---|---|
| MAE | mean of \|actual - predicted\| | "on average $335 off" | says nothing about big misses |
| RMSE | sqrt of mean squared error | $427 - larger, because squaring punishes big misses | dominated by outliers |
| R-squared | variance explained vs mean-only baseline | "97% of the story captured" | inflates on synthetic/easy data; meaningless without context |
| MAPE | percentage error | ratio-feel ("8% off") | explodes near zero targets |

### Stratified CV for regression?

Classification stratifies on the label. Regression has no classes, so plain `KFold` is standard. If the target is strongly skewed (salaries!), stratifying on target *deciles* keeps every fold representative:

```python
strata = pd.qcut(y, q=10, labels=False, duplicates="drop").to_numpy()
# then StratifiedKFold over strata - guard: min class size must be >= n_splits
```

This series keeps the demo on plain `KFold` (simpler, sufficient for a well-behaved target) and reserves the decile trick for skewed real-world targets.

### Linear vs regularised vs forest - the decision rule

| Evidence | Choose |
|---|---|
| linear within noise of the best | **linear** - auditable coefficients, milliseconds, explainable salary policy |
| ridge/lasso clearly ahead | keep regularisation (collinearity present) |
| forest clearly ahead | interactions matter - but audit fairness implications before use |
| all equal | simplest, always |

In our run plain OLS won (MAE 334.6 vs forest 344.8) - and Ridge *lost* to plain OLS because there is no harmful collinearity to suppress. Regularisation is insurance: uninsured risks cost nothing.

Next: [Part 06 - Cross-Validation and Tuning](./part-06-cross-validation-and-tuning.md)
