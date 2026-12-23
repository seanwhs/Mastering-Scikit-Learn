"""One source of truth for paths, seeds and constants.

Every module that needs a path, a random seed or a feature list imports it
from here - never from a magic literal buried in the code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Project root = the folder that contains attritionguard/, scripts/, data/, artifacts/
PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    """Immutable application settings - change here, nowhere else."""

    # Reproducibility
    random_seed: int = 42

    # Data locations
    data_dir: Path = PROJECT_ROOT / "data"
    data_file: Path = PROJECT_ROOT / "data" / "employees.csv"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    model_file: Path = PROJECT_ROOT / "artifacts" / "attrition_pipeline.joblib"
    metadata_file: Path = PROJECT_ROOT / "artifacts" / "metadata.json"
    metrics_file: Path = PROJECT_ROOT / "artifacts" / "metrics.json"

    # Dataset generation
    n_employees: int = 1_200

    # Column contract (the single vocabulary used everywhere)
    target_column: str = "attrition"
    numeric_features: tuple[str, ...] = (
        "age",
        "tenure_months",
        "monthly_income",
        "overtime_hours",
        "commute_km",
        "engagement_score",
    )
    categorical_features: tuple[str, ...] = (
        "department",
        "job_level",
        "performance_rating",
    )
    id_column: str = "employee_id"

    # Allowed categorical values (validation contract for the API layer)
    departments: tuple[str, ...] = (
        "Engineering",
        "Sales",
        "Customer Support",
        "Finance",
        "Operations",
        "People Ops",
    )
    job_levels: tuple[str, ...] = ("Junior", "Associate", "Senior", "Lead", "Principal")
    performance_ratings: tuple[str, ...] = ("Developing", "Solid", "Outstanding")

    # Split strategy: 60% train / 20% validation / 20% test
    test_size: float = 0.20
    validation_size: float = 0.20  # share of the full dataset

    # Cross-validation
    cv_folds: int = 5

    # Serving
    decision_threshold: float = 0.50  # overwritten by evaluate.py once tuned
    psi_warning: float = 0.10
    psi_action: float = 0.25

    # Derived
    features: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        # object.__setattr__ because the dataclass is frozen
        object.__setattr__(
            self,
            "features",
            self.numeric_features + self.categorical_features,
        )


SETTINGS = Settings()
