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
