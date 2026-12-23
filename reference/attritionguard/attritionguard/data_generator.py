"""Synthetic employee dataset generator (sample data, deterministic).

The generator encodes plausible HR relationships:

* income rises with job level, age and tenure;
* overtime and low engagement push attrition risk up;
* performance rating loosely tracks engagement;
* two columns (overtime_hours, engagement_score) contain deliberate
  missing values so imputation can be demonstrated end-to-end.

Everything is driven by one seed, so every run produces the exact same file.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from attritionguard.settings import SETTINGS


def generate_employees(n: int = SETTINGS.n_employees, seed: int = SETTINGS.random_seed) -> pd.DataFrame:
    """Return a synthetic employee table of ``n`` rows with an ``attrition`` target."""
    rng = np.random.default_rng(seed)

    departments = SETTINGS.departments
    levels = SETTINGS.job_levels

    # ── Demographics and job structure ────────────────────────────────
    level_idx = rng.choice(len(levels), size=n, p=[0.34, 0.27, 0.22, 0.11, 0.06])
    dept_idx = rng.choice(len(departments), size=n)
    age = rng.integers(22, 58, size=n)
    tenure_months = np.clip(rng.normal(6.2, 4.5, size=n).round() * 12 + rng.integers(0, 12, size=n), 3, 380)

    # ── Income: driven by level, age and tenure (plus noise) ──────────
    level_base_income = np.array([3_200.0, 4_600.0, 6_400.0, 8_800.0, 11_500.0])
    income = (
        level_base_income[level_idx]
        * (1 + 0.004 * np.clip(age - 30, 0, None))
        + rng.normal(0, 420, size=n)
    ).clip(2_200, 14_000).round(0)

    # ── Behavioural signals ───────────────────────────────────────────
    commute_km = np.abs(rng.normal(11.5, 7.0, size=n)).round(1).clip(0.5, 60)
    engagement = np.clip(rng.normal(72, 11, size=n), 25, 98).round(1)
    overtime = np.clip(rng.gamma(2.4, 2.6, size=n), 0, 28).round(1)

    # ── Performance rating loosely follows engagement ─────────────────
    rating = np.where(
        engagement > 80, "Outstanding",
        np.where(engagement > 62, "Solid", "Developing"),
    )
    flip = rng.random(n) < 0.12  # 12% of ratings are noise
    rating = np.where(flip, rng.choice(SETTINGS.performance_ratings, size=n), rating)

    # ── Attrition target from filled copies (missingness comes later) ─
    ot_filled = np.where(np.isnan(overtime), 6.2, overtime)
    eng_filled = np.where(np.isnan(engagement), 72.0, engagement)
    logit = (
        -3.43
        + 0.220 * ot_filled
        + 0.100 * (72 - eng_filled)
        + 0.012 * commute_km
        - 0.021 * (age - 40)
        - 0.35 * (rating == "Outstanding")
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    attrition = rng.binomial(1, prob)

    # ── Inject missing values AFTER the target exists ─────────────────
    overtime[rng.random(n) < 0.08] = np.nan
    engagement[rng.random(n) < 0.04] = np.nan

    df = pd.DataFrame(
        {
            SETTINGS.id_column: [f"EMP-{10_001 + i}" for i in range(n)],
            "age": age,
            "department": [departments[i] for i in dept_idx],
            "job_level": [levels[i] for i in level_idx],
            "monthly_income": income.astype(int),
            "tenure_months": tenure_months.astype(int),
            "overtime_hours": overtime,
            "commute_km": commute_km,
            "engagement_score": engagement,
            "performance_rating": rating,
            SETTINGS.target_column: attrition,
        }
    )
    return df


if __name__ == "__main__":  # pragma: no cover
    frame = generate_employees()
    print(frame.head())
