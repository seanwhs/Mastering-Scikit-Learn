# Part 00 - Introduction: Product, Architecture and the Road Ahead

**Status:** Completed [-] | Active: [Part 00 - Introduction](./part-00-introduction.md) | Next: [Part 01 - Environment and Project Skeleton](./part-01-environment-and-project-skeleton.md)

> **Series:** Engineering scikit-learn, end to end - building **AttritionGuard**, a production-grade employee-attrition prediction service.
> **Stack:** Python 3.12 - scikit-learn 1.5+ - pandas - NumPy - FastAPI - pytest - Docker.

Welcome to the series. By the last part you will have built and deployed a complete machine learning **service** - not a notebook. Every part follows the same rhythm for each implementation step: **The Target** (what we are about to have), **The Concept** (what/why/how, with an analogy), **The Implementation** (complete code, exact paths, "why" comments), and **The Verification** (commands, expected output, troubleshooting).

---

## 1. Product and Learning Outcomes

### 1.1 The product

**AttritionGuard** predicts which employees are likely to leave a fictional 1,200-person company, exposes the prediction through a validated HTTP API, and monitors itself for data drift. One synthetic dataset (seed 42, marked as sample data), one pipeline, one artifact format, one alarm rule - and every number in this series is reproducible on your machine, today, for free.

| Capability | Where it lands |
|---|---|
| Deterministic synthetic HR dataset with deliberate missing values | Part 02 |
| One source of truth for every constant (paths, seeds, feature lists) | Part 01 |
| Leak-free preprocessing pipeline (`ColumnTransformer` + `Pipeline`) | Part 03 |
| Five candidate classifiers, honest model selection | Part 04 |
| Regression companion (salary line) with residual diagnostics | Part 05 |
| Cross-validation, grid vs randomized search, learning curves | Part 06 |
| Ensembles: random forest, gradient boosting, soft voting | Part 07 |
| Clustering, PCA and anomaly detection | Part 08 |
| Artifact + metadata sidecar, FastAPI service, Dockerfile | Part 09 |
| Tests, logging, PSI drift monitor | Part 10 |

### 1.2 What you will be able to do afterwards

1. **Explain** data leakage in all its forms and prevent it structurally with pipelines - not willpower.
2. **Train and select** models with stratified cross-validation, quoting a mean and a wobble, and score a test fold exactly once.
3. **Tune** hyperparameters with a compute budget instead of a prayer (grid vs randomized, with the arithmetic to defend the choice).
4. **Read** precision/recall trade-offs like a business owner and choose a decision threshold on purpose.
5. **Ship** a fitted pipeline as a versioned artifact behind a validated API, in a container, for $0.
6. **Monitor** a live model with PSI and say "retrain / investigate / wait" like an operator, not a gambler.
7. **Test** all of the above - nine tests that turn discipline into executable guarantees.

---

## 2. Target Audience and Prerequisites

**You:** smart and curious, not a mind-reader. You have written Python functions, used `pip`, and ideally met pandas once or twice. Every term is defined at first use; every concept gets what/why/when/how.

| Prerequisite | Level needed | Refresher |
|---|---|---|
| Python | functions, imports, f-strings, basic types | Part 01 walks the environment |
| Terminal | run commands, edit files | each verification block is copy-pasteable |
| pandas | `read_csv`, `groupby` (nice-to-have) | Part 02 builds the data from scratch |
| Statistics | mean/median, "probability" intuition | explained inline where used |
| ML | **none** | that is the point of the series |

**Time budget:** 45-90 minutes per part, about 12 hours for the series including the Companion Workbook labs.

---

## 3. End-to-End System Architecture

### 3.1 The flow (Mermaid)

```mermaid
flowchart TD
    A[scripts/generate_data.py\nseed 42 - 1,200 employees] --> B[data/employees.csv]
    B --> C[scripts/train.py\n60/20/20 stratified split]
    C --> D[Pipeline: ColumnTransformer\nimpute + scale / impute + one-hot]
    D --> E[Model factory\n5 candidates cross-validated]
    E --> F[winner refit on train+val\nartifacts/attrition_pipeline.joblib]
    F --> G[scripts/evaluate.py\nthreshold sweep on validation]
    G --> H[artifacts/metadata.json\nversion - threshold - metrics]
    F --> I[FastAPI attritionguard.service\npydantic-validated /predict]
    I --> J[DriftMonitor - PSI\nstable / warning / action]
    J --> K[retrain loop\nsame four commands]
```

### 3.2 The same flow (ASCII, for your terminal heart)

```text
             seed 42
                |
   scripts/generate_data.py
                v
        data/employees.csv  (1,200 rows, 19.1% attrition, 2 columns with NaN)
                |
        scripts/train.py
                |
   +------------+-------------+
   | 60% train | 20% val | 20% test (sealed) |
   +------------+-------------+
                |
     Pipeline( ColumnTransformer -> Model )
     - numeric:  median impute -> StandardScaler
     - category: mode impute  -> OneHotEncoder(handle_unknown="ignore")
     - remainder="drop": ids and targets NEVER enter the matrix
                |
     StratifiedKFold(5) x 5 candidates -> val AUC -> winner
                |
     refit(train+val) -> joblib artifact + metadata sidecar
                |
     scripts/evaluate.py: threshold sweep on val, ONE test verdict
                |
     uvicorn attritionguard.service:app
        POST /predict  (pydantic contract, version in every response)
                |
     DriftMonitor (PSI < 0.10 stable | 0.10-0.25 warning | > 0.25 action)
                |
     retrain = the same four commands, a new artifact version
```

### 3.3 The six layers (and the part that builds each)

| Layer | Job | Part |
|---|---|---|
| 6. Serving & monitoring | FastAPI, drift alarms, versioned responses | 09, 10 |
| 5. Evaluation | stratified CV, honest test fold, thresholds | 04, 06 |
| 4. Model | factory of candidates, ensembles | 04, 07 |
| 3. Feature pipeline | impute/scale/encode inside one fitted object | 03 |
| 2. Contracts | settings.py, pydantic schemas, tests | 01, 09, 10 |
| 1. Data | generator, quality gate | 02 |

---

## 4. Series Roadmap and Milestones

| Part | Milestone you can demo | Gate (do not continue until...) |
|---|---|---|
| 00 - Introduction | you can draw the architecture from memory | you know why the test set stays sealed |
| 01 - Environment & skeleton | `python -c "import sklearn"` works in a venv | versions print |
| 02 - Dataset | `employees.csv` + quality report | rate is 19.1% on rerun |
| 03 - Pipeline | `pytest tests/test_preprocessing.py` green | 4 tests pass |
| 04 - Classification | `scripts/train.py` table | test AUC ~0.80 seen once |
| 05 - Regression | `scripts/regression_demo.py` scorecard | residual correlation read |
| 06 - Tuning | `scripts/tune.py` budget report | grid vs randomized explained |
| 07 - Ensembles | soft-voting committee measured | verdict sentence written |
| 08 - Unsupervised | k-sweep + DBSCAN watchlist | k chosen with evidence |
| 09 - Serving | `curl /predict` returns a versioned prediction | 422s observed |
| 10 - Tests & drift | 9 tests green + PSI alarm demo | drift call defended |

---

## 5. Workspace Directory Tree and Setup

This is the tree we converge on. Parts 01-02 create the skeleton and the data folder; every later part fills one module.

```text
attritionguard/
|-- pyproject.toml             # package + dependencies (Part 01)
|-- requirements.txt           # pinned stack (Part 01)
|-- Dockerfile                 # $0 deployment (Part 09)
|-- attritionguard/            # the importable package
|   |-- __init__.py
|   |-- settings.py            # constants: one source of truth (Part 01)
|   |-- data_generator.py      # synthetic employees (Part 02)
|   |-- preprocessing.py       # leak-free pipeline (Part 03)
|   |-- models.py              # candidate factory + grids (Part 04)
|   |-- drift.py               # PSI monitor (Part 10)
|   `-- service.py             # FastAPI app (Part 09)
|-- scripts/
|   |-- generate_data.py       # writes data + quality report (Part 02)
|   |-- train.py               # honest training loop (Part 04)
|   |-- evaluate.py            # thresholds + one test verdict (Part 04)
|   |-- tune.py                # grid vs randomized (Part 06)
|   |-- regression_demo.py     # salary line (Part 05)
|   `-- drift_demo.py          # three simulated months (Part 10)
|-- tests/
|   |-- test_preprocessing.py  # leakage guarantees (Part 03)
|   `-- test_service.py        # API contract (Part 09)
|-- data/                      # generated, never committed by hand
`-- artifacts/                 # generated: .joblib + metadata.json
```

**Setup commands** (full walkthrough in Part 01):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import sklearn, pandas, fastapi; print('stack ready')"
```

---

## 6. How to Work Through a Part

1. Read **The Target** - know what you are building before typing.
2. Read **The Concept** - especially the analogy; it is what you will remember in an incident.
3. Type (do not paste) **The Implementation** - muscle memory matters; the "why" comments are the real content.
4. Run **The Verification** and compare output to the expected block. If it differs: troubleshooting table first, then the Companion Workbook's matching lab.
5. Commit. Every part is one commit-sized step; `git diff` between parts tells the story of the system.

**Secret hygiene note:** this project uses no API keys, no tokens, no external services - everything runs locally. If you later add credentials for a real deployment, they belong in environment variables, never in `settings.py`, and never in git.

**Deep dives:** trade-off analysis and reference tables live in each part's closing **Deep Dive & Reference** section - the "why this and not that" pages you will revisit after the series.

Next: [Part 01 - Environment and Project Skeleton](./part-01-environment-and-project-skeleton.md)
