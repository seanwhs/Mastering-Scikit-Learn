"""Simulate three production months and watch PSI react.

Usage:
    python scripts/drift_demo.py
"""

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

    rng = np.random.default_rng(7)
    month_batches = {
        "month 1 (typical)": X.sample(300, random_state=11).reset_index(drop=True),
        "month 2 (overtime creeps up)": None,
        "month 3 (engagement slump)": None,
    }
    m2 = X.sample(300, random_state=12).reset_index(drop=True).copy()
    m2["overtime_hours"] = (m2["overtime_hours"].fillna(6.2) + 2.0).clip(0, 40)
    month_batches["month 2 (overtime creeps up)"] = m2

    m3 = X.sample(300, random_state=13).reset_index(drop=True).copy()
    m3["overtime_hours"] = (m3["overtime_hours"].fillna(6.2) + 4.0).clip(0, 40)
    m3["engagement_score"] = (m3["engagement_score"].fillna(72.0) - 8.0).clip(0, 100)
    m3["monthly_income"] = (m3["monthly_income"] * 1.10).clip(2_200, 14_000)
    month_batches["month 3 (engagement slump)"] = m3

    for label, batch in month_batches.items():
        report = monitor.compare(batch, warning=SETTINGS.psi_warning, action=SETTINGS.psi_action)
        top = max(report.psi_by_feature, key=report.psi_by_feature.get)
        probs = pipeline.predict_proba(batch)[:, 1]
        print(f"{label:34s} status={report.status:8s} max PSI={report.max_psi:6.3f} "
              f"(worst feature: {top})  mean predicted prob={probs.mean():.3f}")


if __name__ == "__main__":
    main()
