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
