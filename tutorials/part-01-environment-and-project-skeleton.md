# Part 01 - Environment and Project Skeleton

**Status:** Completed [Part 00 - Introduction](./part-00-introduction.md) | Active: [Part 01 - Environment and Project Skeleton](./part-01-environment-and-project-skeleton.md) | Next: [Part 02 - Generating the Dataset](./part-02-generating-the-dataset.md)

---

## Step 1.1 - A Python 3.12 virtual environment

### The Target

An isolated environment with Python 3.12 and the exact stack the whole series uses - and a one-command check that proves it.

### The Concept

**What:** a virtual environment is a private folder of Python packages, separate from your operating system's Python. **Why:** two projects on one machine inevitably need different versions of the same library; isolation makes "works on my machine" reproducible on *any* machine. Analogy: a venv is a packed lunchbox - your kitchen (system Python) may hold everything, but you only carry what this project eats. **When:** always, from the first `pip install` of any project; there is no situation where a global install is better. **How:** the standard library's `venv` module creates the folder; `source .../activate` puts it first on your `PATH`, so `python` and `pip` resolve to the box, not the kitchen.

### The Implementation

```bash
# exact commands - run from wherever you keep projects
mkdir attritionguard && cd attritionguard
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
```

Create `requirements.txt` (why each line is pinned with `>=` floors: bug fixes are welcome, API changes are not - a lockfile-style exact pin comes when you deploy in Part 09):

```text
# requirements.txt - the series stack
numpy>=2.0            # arrays and random generators
pandas>=2.2           # tables
scikit-learn>=1.5     # the star of the show
joblib>=1.3           # artifact persistence (ships with sklearn's ecosystem)
fastapi>=0.115        # the inference API (Part 09)
pydantic>=2.9         # request contracts (Part 09)
uvicorn>=0.32         # the server that runs FastAPI
pytest>=8.3           # the test suite (Part 03 onward)
httpx>=0.27           # FastAPI's test client transport
```

```bash
pip install -r requirements.txt
```

### The Verification

```bash
python - <<'EOF'
import sys, sklearn, pandas, numpy, joblib, fastapi, pydantic
print("python", sys.version.split()[0])
print("sklearn", sklearn.__version__)
print("pandas", pandas.__version__)
print("numpy", numpy.__version__)
print("fastapi", fastapi.__version__)
EOF
```

Expected output (minor patch versions may differ):

```text
python 3.12.16
sklearn 1.5.2
pandas 2.2.3
numpy 2.1.3
fastapi 0.128.0
```

| Symptom | Cause | Fix |
|---|---|---|
| `python3.12: command not found` | only a different Python installed | install 3.12 (pyenv or system package), or use any Python >= 3.11 and adjust |
| `pip install` times out | corporate proxy | export `HTTPS_PROXY`, retry |
| `source: not found` on Windows | bash vs PowerShell | use `.venv\Scripts\Activate.ps1` |

---

## Step 1.2 - The package skeleton

### The Target

An importable package `attritionguard` with `__init__.py`, a `scripts/` folder for commands, `tests/` for guarantees, and `pyproject.toml` so the project installs as a real package.

### The Concept

**What:** a package is a folder with an `__init__.py` that Python can import; `pyproject.toml` is the standard file that declares the package, its dependencies and tool settings. **Why:** scripts that `import` each other by accident of file location break the moment anything moves; a package makes imports explicit (`from attritionguard.settings import SETTINGS`) and lets pytest, uvicorn and Docker all find the same code. Analogy: the difference between loose tools in a drawer (scripts that depend on your current directory) and a toolbox with labels (a package). **When:** the moment a project has more than one file. **How:** create the tree below, then a minimal `pyproject.toml`.

### The Implementation

```bash
mkdir -p attritionguard scripts tests data artifacts
touch attritionguard/__init__.py
```

```python
# attritionguard/__init__.py
"""attritionguard - employee attrition prediction service.

Reference implementation for the Mastering Scikit-Learn suite.
All sample data produced by the generator is synthetic and deterministic.
"""

__version__ = "1.0.0"
```

```toml
# pyproject.toml
[project]
name = "attritionguard"
version = "1.0.0"
description = "Employee attrition prediction service built with scikit-learn"
requires-python = ">=3.12"
dependencies = [
    "numpy>=2.0", "pandas>=2.2", "scikit-learn>=1.5", "joblib>=1.3",
    "fastapi>=0.115", "pydantic>=2.9", "uvicorn>=0.32",
]

[project.optional-dependencies]
dev = ["pytest>=8.3", "httpx>=0.27"]

[build-system]
requires = ["setuptools>=75"]
build-backend = "setuptools.build_meta"

[tool.setuptools]
packages = ["attritionguard"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q"
```

Install it in editable mode, so imports always resolve no matter where you run pytest from:

```bash
pip install -e .
```

### The Verification

```bash
python -c "import attritionguard; print(attritionguard.__version__)"
pytest --collect-only -q 2>/dev/null | tail -1
```

Expected:

```text
1.0.0
no tests collected (or: 0 tests) - tests arrive in Part 03
```

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: attritionguard` | ran without `pip install -e .` | run it, retry |
| pytest picks up wrong tests | wrong cwd | always run from the project root |
| `error: editable install needs pip>=21` | ancient pip | `python -m pip install --upgrade pip` |

---

## Step 1.3 - settings.py: one source of truth

### The Target

A frozen `Settings` dataclass that owns every path, seed, column name and threshold the series will ever use - exposed as one `SETTINGS` object.

### The Concept

**What:** one module that maps *names to values* for everything the project treats as configuration. **Why:** duplicated constants rot; the moment "Engineering" is spelled in three files, one will drift and you will debug a mystery that was a typo. Analogy: settings.py is the building's address plate - every service, mail courier and visitor reads the same plate instead of guessing. **When:** from the first script. Retrofitting configuration into an existing codebase costs an afternoon; building with it costs minutes. **How:** a `@dataclass(frozen=True)` - frozen means any accidental mutation raises immediately - with defaults, one derived field computed in `__post_init__`, and a single instance `SETTINGS`.

### The Implementation

```python
# attritionguard/settings.py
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
        "age", "tenure_months", "monthly_income",
        "overtime_hours", "commute_km", "engagement_score",
    )
    categorical_features: tuple[str, ...] = (
        "department", "job_level", "performance_rating",
    )
    id_column: str = "employee_id"

    # Allowed categorical values (validation contract for the API layer)
    departments: tuple[str, ...] = (
        "Engineering", "Sales", "Customer Support",
        "Finance", "Operations", "People Ops",
    )
    job_levels: tuple[str, ...] = ("Junior", "Associate", "Senior", "Lead", "Principal")
    performance_ratings: tuple[str, ...] = ("Developing", "Solid", "Outstanding")

    # Split strategy: 60% train / 20% validation / 20% test
    test_size: float = 0.20
    validation_size: float = 0.20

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
            self, "features", self.numeric_features + self.categorical_features,
        )


SETTINGS = Settings()
```

Design notes, because the comments matter more than the lines:

- **`frozen=True`** - a training script cannot "temporarily" change the seed mid-run; it crashes instead, which is the correct outcome.
- **`tuple[str, ...]`, not `list[str]`** - immutable by type as well as by intent.
- **`features` derived in `__post_init__`** - callers never re-stitch numeric + categorical lists (that stitching is exactly the kind of duplicated logic that drifts).

### The Verification

```bash
python - <<'EOF'
from attritionguard.settings import SETTINGS
print("features:", SETTINGS.features)
print("seed:", SETTINGS.random_seed)
print("data file:", SETTINGS.data_file)
try:
    SETTINGS.random_seed = 43
except Exception as e:
    print("frozen works:", type(e).__name__)
EOF
```

Expected:

```text
features: ('age', 'tenure_months', 'monthly_income', 'overtime_hours', 'commute_km', 'engagement_score', 'department', 'job_level', 'performance_rating')
seed: 42
data file: /home/you/attritionguard/data/employees.csv
frozen works: FrozenInstanceError
```

| Symptom | Cause | Fix |
|---|---|---|
| `FrozenInstanceError` on your own code | you tried to mutate a setting | create a new Settings or move the value into a function argument |
| wrong project root | settings.py moved out of the package | keep it at `attritionguard/settings.py` exactly |
| `Path` printed as string with `\\` | Windows - expected | pathlib handles separators everywhere else |

---

## Deep Dive and Reference

### Why a frozen dataclass and not `config.yaml`?

| Option | Pros | Cons | Verdict |
|---|---|---|---|
| Python constants in code | no parser, type-checked, greppable | needs code edit per change | **this series** - values change with code |
| YAML/JSON config | ops-friendly, no redeploy | schema drift, no typing, another failure mode | adopt at scale with a config library |
| Environment variables | 12-factor, secrets-safe | only flat strings; validation needed | use for secrets/deployment overrides only |

The rule of thumb this series follows: **defaults live in settings.py; deployment overrides live in environment variables; secrets live in neither** (secrets come from a secret manager or the environment, and never enter git).

### The commit habit

```bash
git init
git add pyproject.toml requirements.txt attritionguard/settings.py attritionguard/__init__.py
git commit -m "part 01: environment, package skeleton, settings contract"
```

Next: [Part 02 - Generating the Dataset](./part-02-generating-the-dataset.md)
