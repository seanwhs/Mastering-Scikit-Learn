"""Hyperparameter search demo: GridSearchCV vs RandomizedSearchCV.

Usage:
    python scripts/tune.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, train_test_split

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
    cv = StratifiedKFold(n_splits=SETTINGS.cv_folds, shuffle=True, random_state=SETTINGS.random_seed)

    # ── Grid search: exhaustive over a small, hand-picked grid ────────
    pipe = build_pipeline(MODEL_FACTORY["logistic_regression"])
    grid = MODEL_GRIDS["logistic_regression"]
    t0 = time.time()
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc", n_jobs=-1, refit=False)
    gs.fit(X_train, y_train)
    elapsed_grid = time.time() - t0
    n_grid_fits = len(gs.cv_results_["params"]) * SETTINGS.cv_folds
    print(f"GridSearchCV: {len(gs.cv_results_['params'])} combos x {SETTINGS.cv_folds} folds "
          f"= {n_grid_fits} fits in {elapsed_grid:.1f}s")
    print(f"  best CV AUC: {gs.best_score_:.4f}  params: {gs.best_params_}")

    # ── Randomized search: 20 samples from the forest grid ────────────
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
    print(f"RandomizedSearchCV: 20 samples x {SETTINGS.cv_folds} folds = {n_rand_fits} fits in {elapsed_rand:.1f}s")
    print(f"  best CV AUC: {rs.best_score_:.4f}  params: {rs.best_params_}")


if __name__ == "__main__":
    main()
