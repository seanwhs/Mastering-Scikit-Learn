"""The leak-free preprocessing pipeline.

Design rules enforced here:

1. Every transformation lives inside an sklearn ``Pipeline``/``ColumnTransformer``.
2. The pipeline is fitted on TRAINING DATA ONLY - it is applied (not fitted)
   to validation, test and live traffic.
3. Imputation statistics, scaling statistics and category vocabularies are
   therefore learned exclusively from the training fold.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from attritionguard.settings import SETTINGS


def build_preprocessor(
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> ColumnTransformer:
    """Return the (unfitted) preprocessing block.

    Feature lists default to the classification contract in settings.py, but
    can be overridden (the regression experiments predict ``monthly_income``
    and therefore exclude it from the numeric list).

    * Numeric features: median imputation -> standard scaling.
      Median is preferred over the mean because a few extreme overtime
      values (crunch weeks) would otherwise drag the imputation value up.
    * Categorical features: most-frequent imputation -> one-hot encoding.
      ``handle_unknown="ignore"`` means a department that never appeared in
      training (a reorganisation, a typo in live data) produces an all-zero
      row instead of crashing the service.
    """
    numeric = list(numeric_features or SETTINGS.numeric_features)
    categorical = list(categorical_features or SETTINGS.categorical_features)
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric),
            ("categorical", categorical_pipeline, categorical),
        ],
        remainder="drop",  # ids and targets must never leak into the model
    )


def build_pipeline(
    model,
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> Pipeline:
    """Wrap a scikit-learn estimator behind the shared preprocessor."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
            ("model", model),
        ]
    )
