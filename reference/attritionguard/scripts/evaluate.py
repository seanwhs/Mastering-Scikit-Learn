"""Threshold tuning and honest final scoring.

The model outputs a probability; the business needs a decision. The flow is
deliberately arranged so that every fold is used exactly once:

1. rebuild the winning architecture and fit it on the TRAIN fold only;
2. sweep thresholds on the unseen VALIDATION fold, pick the F1-optimal one;
3. refit the winner on train + validation (the artifact that will ship);
4. score the untouched TEST fold exactly once at the chosen threshold;
5. persist the shipping artifact and the tuned threshold.

Step 3 matters: the production model should learn from every labelled row we
own - but the threshold must come from out-of-sample evidence, which is why
it is chosen before the refit.

Usage:
    python scripts/evaluate.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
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
    candidate = build_pipeline(RandomForestClassifier(n_estimators=300, random_state=SETTINGS.random_seed))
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
    shipping = build_pipeline(RandomForestClassifier(n_estimators=300, random_state=SETTINGS.random_seed))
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
