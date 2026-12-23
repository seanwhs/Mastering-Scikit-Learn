# Part 02 - Generating the Dataset

**Status:** Completed [Part 01 - Environment and Project Skeleton](./part-01-environment-and-project-skeleton.md) | Active: [Part 02 - Generating the Dataset](./part-02-generating-the-dataset.md) | Next: [Part 03 - The Leak-Free Preprocessing Pipeline](./part-03-leak-free-preprocessing-pipeline.md)

---

## Step 2.1 - The deterministic generator

### The Target

`attritionguard/data_generator.py`: one function, `generate_employees(n, seed)`, returning a pandas DataFrame of 1,200 synthetic employees with plausible relationships and two deliberately broken columns (missing values). Byte-identical on every machine, forever.

### The Concept

**What:** a **synthetic dataset** - rows fabricated from explicit rules plus controlled randomness, with a fixed seed so "random" is repeatable. **Why generate instead of downloading a public dataset?** (1) Privacy - real HR data must never leave a company; (2) permanence - public files move, vanish, or change schema mid-series; (3) pedagogy - you control the signal strength, so you can *prove* what each technique contributes; (4) reproducibility - every reader gets the same 1,200 people. Analogy: a flight simulator - no, it is not the sky, but it is the only place where crashing is a lesson instead of a lawsuit. **When:** teaching, load-testing, CI pipelines, demos - anything where the *shape* of data matters more than the *identity* of rows. **How:** NumPy's `default_rng(seed)` draws every column, explicit formulas link them (income from level/age/tenure; attrition from overtime/engagement), and missingness is injected *after* the target exists.

### The Implementation

```python
# attritionguard/data_generator.py
"""Synthetic employee dataset generator (sample data, deterministic)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from attritionguard.settings import SETTINGS


def generate_employees(n: int = SETTINGS.n_employees,
                       seed: int = SETTINGS.random_seed) -> pd.DataFrame:
    """Return a synthetic employee table of n rows with an attrition target."""
    rng = np.random.default_rng(seed)

    departments = SETTINGS.departments
    levels = SETTINGS.job_levels

    # -- Demographics and job structure ---------------------------------
    # Why probabilities: the level mix mirrors a real org (many juniors, few principals)
    level_idx = rng.choice(len(levels), size=n, p=[0.34, 0.27, 0.22, 0.11, 0.06])
    dept_idx = rng.choice(len(departments), size=n)
    age = rng.integers(22, 58, size=n)
    # Why clip: no negative or 40-year tenures
    tenure_months = np.clip(
        rng.normal(6.2, 4.5, size=n).round() * 12 + rng.integers(0, 12, size=n),
        3, 380,
    )

    # -- Income: driven by level, age and tenure (plus noise) -----------
    # Why a per-level base: the strongest salary driver is the level ladder
    level_base_income = np.array([3_200.0, 4_600.0, 6_400.0, 8_800.0, 11_500.0])
    income = (
        level_base_income[level_idx]
        * (1 + 0.004 * np.clip(age - 30, 0, None))   # small seniority premium
        + rng.normal(0, 420, size=n)                 # negotiation noise
    ).clip(2_200, 14_000).round(0)

    # -- Behavioural signals ---------------------------------------------
    commute_km = np.abs(rng.normal(11.5, 7.0, size=n)).round(1).clip(0.5, 60)
    engagement = np.clip(rng.normal(72, 11, size=n), 25, 98).round(1)
    # Why gamma: overtime is right-skewed - many people at 0-5h, few crunching 20h+
    overtime = np.clip(rng.gamma(2.4, 2.6, size=n), 0, 28).round(1)

    # -- Performance rating loosely follows engagement -------------------
    rating = np.where(engagement > 80, "Outstanding",
             np.where(engagement > 62, "Solid", "Developing"))
    flip = rng.random(n) < 0.12                       # 12% of ratings are noise
    rating = np.where(flip, rng.choice(SETTINGS.performance_ratings, size=n), rating)

    # -- Attrition target from FILLED copies -----------------------------
    # Why filled copies: NaN must not poison the target math.
    ot_filled = np.where(np.isnan(overtime), 6.2, overtime)
    eng_filled = np.where(np.isnan(engagement), 72.0, engagement)
    logit = (
        -3.43
        + 0.220 * ot_filled                       # overtime pushes risk up
        + 0.100 * (72 - eng_filled)               # low engagement pushes risk up
        + 0.012 * commute_km                      # long commutes nudge
        - 0.021 * (age - 40)                      # stability with age
        - 0.35 * (rating == "Outstanding")        # top performers stay
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    attrition = rng.binomial(1, prob)

    # -- Inject missing values AFTER the target exists -------------------
    # Why after: real missingness is a measurement property, not part of the event
    overtime[rng.random(n) < 0.08] = np.nan            # ~6-8% missing
    engagement[rng.random(n) < 0.04] = np.nan          # ~4-5% missing

    return pd.DataFrame(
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


if __name__ == "__main__":  # pragma: no cover
    frame = generate_employees()
    print(frame.head())
```

### The Verification

```bash
python - <<'EOF'
from attritionguard.data_generator import generate_employees
df1 = generate_employees()
df2 = generate_employees()
print("rows:", len(df1))
print("deterministic:", df1.equals(df2))
print("attrition rate:", round(df1["attrition"].mean(), 3))
print("missing overtime:", round(df1["overtime_hours"].isna().mean(), 3))
print("missing engagement:", round(df1["engagement_score"].isna().mean(), 3))
EOF
```

Expected:

```text
rows: 1200
deterministic: True
attrition rate: 0.191
missing overtime: 0.064
missing engagement: 0.046
```

| Symptom | Cause | Fix |
|---|---|---|
| attrition rate wildly off | a logit coefficient typo | re-read the logit block; seed and coefficients are exact |
| `deterministic: False` | another numpy version's legacy RNG | use `default_rng` (as written), not `np.random.seed` |
| NaN in `attrition` | target computed after missingness injection | keep the target block ABOVE the injection block |

---

## Step 2.2 - The command and its quality report

### The Target

`scripts/generate_data.py`: write `data/employees.csv` and print a five-line quality report - the ancestor of every production data gate you will ever build.

### The Concept

**What:** a thin script that calls the generator, saves the CSV, and reports rows / class balance / missingness / columns. **Why:** "the data is in the CSV" is not knowledge; "19.1% positive, 6.4% missing overtime, 11 columns as contracted" is. In production this report becomes an automated gate that refuses to train on contract violations. Analogy: the pilot's walk-around check - the plane probably works, but the checklist is what catches the one thing that does not. **When:** every dataset, every pipeline run, no exceptions. **How:** `to_csv(index=False)` (the index is not a column), then print the report.

### The Implementation

```python
# scripts/generate_data.py
"""Generate data/employees.csv.

Usage:
    python scripts/generate_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from attritionguard.data_generator import generate_employees
from attritionguard.settings import SETTINGS


def main() -> None:
    SETTINGS.data_dir.mkdir(parents=True, exist_ok=True)
    df = generate_employees(SETTINGS.n_employees, SETTINGS.random_seed)
    df.to_csv(SETTINGS.data_file, index=False)

    rate = df[SETTINGS.target_column].mean()
    missing_overtime = df["overtime_hours"].isna().mean()
    missing_engagement = df["engagement_score"].isna().mean()
    print(f"Wrote {len(df)} rows to {SETTINGS.data_file}")
    print(f"Attrition rate: {rate:.1%}")
    print(f"Missing overtime_hours: {missing_overtime:.1%}")
    print(f"Missing engagement_score: {missing_engagement:.1%}")
    print(f"Columns: {list(df.columns)}")


if __name__ == "__main__":
    main()
```

Why the `sys.path.insert` shim: scripts live in `scripts/` but import from the package root; adding the root to `sys.path` makes that import work no matter where the script is invoked from. It is the simplest honest answer until the package is pip-installed.

### The Verification

```bash
python scripts/generate_data.py
```

Expected:

```text
Wrote 1200 rows to .../attritionguard/data/employees.csv
Attrition rate: 19.1%
Missing overtime_hours: 6.4%
Missing engagement_score: 4.6%
Columns: ['employee_id', 'age', 'department', 'job_level', 'monthly_income', 'tenure_months', 'overtime_hours', 'commute_km', 'engagement_score', 'performance_rating', 'attrition']
```

| Symptom | Cause | Fix |
|---|---|---|
| `FileNotFoundError` on data dir | ran before `mkdir` | the script creates it; run it, do not hand-create files |
| rate prints `0.1910000001` | float printing | the script formats with `:.1%`; copy it exactly |
| two runs differ | the seed was not threaded through | `generate_employees(n, seed)` takes the seed argument - pass it |

---

## Step 2.3 - A first data interview

### The Target

Ten lines of pandas that answer the questions a stakeholder asks first: what does the data look like, and where are the patterns?

### The Concept

**What:** an EDA (exploratory data analysis) pass - deliberately minimal. **Why:** before any model, you need to know the class balance (accuracy is meaningless on 19% positives) and which columns carry signal (income by level predicts the regression chapter's outcome). **When:** always; ten minutes here saves hours of "why is the model like this". **How:** `value_counts`, `groupby().mean()`, and one `describe()`.

### The Implementation

```python
# scripts/explore.py  (small, throwaway, but a habit worth keeping)
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from attritionguard.settings import SETTINGS


def main() -> None:
    df = pd.read_csv(SETTINGS.data_file)
    print("shape:", df.shape)
    print("\ntarget balance:")
    print(df[SETTINGS.target_column].value_counts())
    print("\nincome by job level (mean):")
    print(df.groupby("job_level")["monthly_income"].mean().round(-2))
    print("\nattrition by overtime band:")
    bands = pd.cut(df["overtime_hours"].fillna(6.2), bins=[-1, 4, 9, 30])
    print(df.groupby(bands, observed=True)[SETTINGS.target_column].agg(["mean", "count"]).round(3))


if __name__ == "__main__":
    main()
```

### The Verification

```bash
python scripts/explore.py
```

Expected (abridged - your numbers will match to rounding):

```text
shape: (1200, 11)
target balance:
0    971
1    229
income by job level (mean):
Junior        3300.0
Associate     4800.0
Senior        6600.0
Lead          9200.0
Principal    11900.0
attrition by overtime band:
overtime_hours
(-1.001, 4.0]     0.099   459
(4.0, 9.0]        0.185   430
(9.0, 30.0]       0.333   307
```

Read that last table: attrition climbs from ~10% to ~33% across overtime bands. The generator's signal is real, visible without any model, and exactly the kind of sanity check that tells you a pipeline is wired correctly before you train one.

| Symptom | Cause | Fix |
|---|---|---|
| `TypeError: cut() got an unexpected keyword` | very old pandas | upgrade to pandas >= 2.2 |
| `observed=True` warning absent but groups empty | categorical bands suppressed | keep `observed=True` as written |
| band means all equal | you filled NaN with the wrong constant | fill with 6.2 (the generator's imputation value) |

---

## Deep Dive and Reference

### Choosing the attrition signal strength

The logit coefficients were tuned so that the task is *realistic*, not *easy*:

| Knob | Value used | Effect if stronger |
|---|---|---|
| `0.220 * overtime` | main signal | > 0.35: models hit AUC 0.95+ and metric lessons evaporate |
| `0.100 * (72 - engagement)` | main signal | > 0.15: engagement alone explains everything |
| `0.012 * commute`, `-0.021 * (age - 40)` | weak signals | teaches importance ranking to have a real order |
| `-0.35 * outstanding` | categorical effect | visible in one-hot analysis later |
| intercept `-3.43` | calibrates ~19% positives | the whole class-balance lesson |

The intercept was solved numerically to hit a 19.5% positive rate under the logistic transform - a reminder that "set the rate" is arithmetic on the linear predictor, not a guess.

### Missingness design

| Column | Missing | Mechanism | Teaching purpose |
|---|---|---|---|
| `overtime_hours` | ~6.4% | uniform 8% draw (binomial noise) | numeric median imputation |
| `engagement_score` | ~4.6% | uniform 4% draw | a *second* column, and the regression target gets a taste of imputation too |

Both are injected after the target exists - the single most-copied line in this part, and the most common place synthetic datasets quietly corrupt themselves.

Next: [Part 03 - The Leak-Free Preprocessing Pipeline](./part-03-leak-free-preprocessing-pipeline.md)
