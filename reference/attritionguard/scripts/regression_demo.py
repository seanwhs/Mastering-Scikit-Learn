"""Regression companion experiment: predict monthly_income.

Used by the regression chapter, Lab 5 and tutorial part 5. Keeps the same
leak-free discipline: pipeline fit on the training fold, scored once on the
test fold.

Usage:
    python scripts/regression_demo.py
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
