"""Population Stability Index (PSI) drift monitoring.

PSI measures how far a live feature (or score) distribution has moved away
from the distribution the model was trained on. The rule of thumb used
across the industry:

    PSI < 0.10          -> stable
    0.10 <= PSI < 0.25  -> warning: investigate
    PSI >= 0.25         -> action: retrain / escalate

The monitor treats the TRAINING sample as the reference window and compares
each production batch against it.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd


def population_stability_index(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """PSI between two 1-D samples.

    Bin edges come from quantiles of the reference (expected) sample, so a
    heavy-tailed feature is split sensibly. Empty bins are floored at 1e-4
    to keep the log finite.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]

    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if edges.size < 2:  # constant feature: any mass outside the edge is shift
        return 0.0 if np.all(np.isclose(actual, edges[0])) else 10.0

    eps = 1e-4
    exp_pct = np.histogram(expected, bins=edges)[0] / max(len(expected), 1)
    act_pct = np.histogram(actual, bins=edges)[0] / max(len(actual), 1)
    exp_pct = np.clip(exp_pct, eps, None)
    act_pct = np.clip(act_pct, eps, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


@dataclass
class DriftReport:
    """Result of comparing one production batch against the reference."""

    n_reference: int
    n_actual: int
    psi_by_feature: dict[str, float] = field(default_factory=dict)
    max_psi: float = 0.0
    status: str = "stable"  # stable | warning | action

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


def categorical_psi(expected, actual, eps: float = 1e-4) -> float:
    """PSI for categorical features: compare category proportions.

    Categories seen in either sample are unioned so a brand-new department
    shows up as a large share shift instead of being silently ignored.
    """
    exp_s = pd.Series(expected).dropna().astype(str)
    act_s = pd.Series(actual).dropna().astype(str)
    cats = sorted(set(exp_s.unique()) | set(act_s.unique()))
    if not cats:
        return 0.0
    exp_pct = exp_s.value_counts(normalize=True).reindex(cats).fillna(0.0).to_numpy()
    act_pct = act_s.value_counts(normalize=True).reindex(cats).fillna(0.0).to_numpy()
    exp_pct = np.clip(exp_pct, eps, None)
    act_pct = np.clip(act_pct, eps, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


class DriftMonitor:
    """Hold the training distribution and score incoming batches.

    Numeric features use quantile-bin PSI; categorical features use
    category-proportion PSI.
    """

    def __init__(self, reference: pd.DataFrame, features: list[str], bins: int = 10):
        self.reference = reference
        self.features = features
        self.bins = bins

    def _psi_for(self, name: str, live: pd.Series) -> float:
        ref = self.reference[name]
        if pd.api.types.is_numeric_dtype(ref):
            return population_stability_index(
                ref.to_numpy(), live.to_numpy(), bins=self.bins
            )
        return categorical_psi(ref.to_numpy(), live.to_numpy())

    def compare(self, live: pd.DataFrame, warning: float = 0.10, action: float = 0.25) -> DriftReport:
        psi_by_feature = {
            name: round(self._psi_for(name, live[name]), 4)
            for name in self.features
            if name in self.reference.columns and name in live.columns
        }
        max_psi = max(psi_by_feature.values(), default=0.0)
        status = "stable"
        if max_psi >= action:
            status = "action"
        elif max_psi >= warning:
            status = "warning"
        return DriftReport(
            n_reference=len(self.reference),
            n_actual=len(live),
            psi_by_feature=psi_by_feature,
            max_psi=round(max_psi, 4),
            status=status,
        )
