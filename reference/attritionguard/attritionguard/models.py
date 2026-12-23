"""The model factory - candidate estimators and their search grids.

Inline estimators scattered through notebooks make experiments impossible to
reproduce. Here every candidate has a name, a configured instance and a
hyperparameter grid, so training scripts loop over the registry instead of
copy-pasting code.
"""

from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from attritionguard.settings import SETTINGS

SEED = SETTINGS.random_seed


def _default_candidates() -> dict[str, object]:
    return {
        "logistic_regression": LogisticRegression(max_iter=1_000, random_state=SEED),
        "knn": KNeighborsClassifier(n_neighbors=15),
        "decision_tree": DecisionTreeClassifier(max_depth=6, random_state=SEED),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=SEED),
        "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=SEED),
    }


MODEL_FACTORY = _default_candidates()


# Search spaces used by scripts/tune.py (GridSearchCV / RandomizedSearchCV)
MODEL_GRIDS: dict[str, dict] = {
    "logistic_regression": {
        "model__C": [0.03, 0.1, 0.3, 1.0, 3.0],
        "model__class_weight": [None, "balanced"],
    },
    "knn": {
        "model__n_neighbors": [5, 9, 15, 25, 41],
        "model__weights": ["uniform", "distance"],
    },
    "decision_tree": {
        "model__max_depth": [3, 5, 6, 8, None],
        "model__min_samples_leaf": [1, 5, 10, 20],
    },
    "random_forest": {
        "model__n_estimators": [150, 300, 600],
        "model__max_depth": [6, 10, None],
        "model__min_samples_leaf": [1, 3, 5],
    },
    "hist_gradient_boosting": {
        "model__learning_rate": [0.03, 0.06, 0.1],
        "model__max_iter": [150, 300],
        "model__max_leaf_nodes": [15, 31],
        "model__l2_regularization": [0.0, 0.5],
    },
}


def make_model(name: str):
    """Instantiate a fresh candidate by name; fail loudly on typos."""
    if name not in MODEL_FACTORY:
        raise KeyError(
            f"Unknown model '{name}'. Known names: {sorted(MODEL_FACTORY)}"
        )
    return MODEL_FACTORY[name]
