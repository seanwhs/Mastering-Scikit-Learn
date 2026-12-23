"""Train every candidate honestly and persist the winner.

Honesty rules implemented here:

* the test set is split off FIRST and untouched until the final report;
* cross-validation happens inside the training fold only;
* the validation fold selects the winner; the test fold scores it once;
* the persisted artifact contains preprocessing + model, never raw targets.

Usage:
    python scripts/train.py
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

    cv = StratifiedKFold(n_splits=SETTINGS.cv_folds, shuffle=True, random_state=SETTINGS.random_seed)
    rows = []
    fitted: dict[str, object] = {}

    for name, model in CANDIDATES.items():
        pipe = build_pipeline(model)
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        pipe.fit(X_train, y_train)
        val_auc = roc_auc_score(y_val, pipe.predict_proba(X_val)[:, 1])
        fitted[name] = pipe
        rows.append({
            "model": name,
            "cv_auc_mean": round(float(cv_scores.mean()), 4),
            "cv_auc_std": round(float(cv_scores.std()), 4),
            "val_auc": round(val_auc, 4),
        })
        print(f"{name:24s} CV-AUC {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})  Val-AUC {val_auc:.4f}")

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
    SETTINGS.metrics_file.write_text(json.dumps({"candidates": rows, "winner": winner_name,
                                                 "test_auc": round(float(test_auc), 4)}, indent=2))
    print(f"Saved {SETTINGS.model_file}")
    print(f"Saved {SETTINGS.metadata_file}")


if __name__ == "__main__":
    main()
