## Appendix A - Full Project Layout

The complete reference implementation ships in `reference/attritionguard`. Every file below is runnable and tested; the tutorials rebuild each one from scratch.

**TEXT - reference/attritionguard/**
```text
attritionguard/
|-- __init__.py            # package version string
|-- settings.py            # one source of truth: paths, seed, column contract, thresholds
|-- data_generator.py      # deterministic synthetic employees.csv
|-- preprocessing.py       # build_preprocessor / build_pipeline (leak-free by construction)
|-- models.py              # MODEL_FACTORY + MODEL_GRIDS (5 candidates)
|-- drift.py               # PSI (numeric + categorical), DriftMonitor, DriftReport
`-- service.py             # FastAPI app: pydantic contract, /health, /predict
scripts/
|-- generate_data.py       # writes data/employees.csv + quality report
|-- train.py               # splits, CV, model selection, artifact + metadata sidecar
|-- evaluate.py            # threshold sweep on validation, one-shot test report
|-- tune.py                # GridSearchCV vs RandomizedSearchCV demo
|-- regression_demo.py     # income prediction: 4 regressors + residual diagnostics
`-- drift_demo.py          # simulates 3 production months, prints PSI alarms
tests/
|-- test_preprocessing.py  # 4 tests: imputation, train-only stats, unknown category, remainder
`-- test_service.py        # 5 tests: health, contract fields, 422s, optional fields
data/
`-- employees.csv          # 1,200 rows (generated)
artifacts/
|-- attrition_pipeline.joblib  # fitted pipeline (preprocessing + model)
`-- metadata.json              # the sidecar: version, features, threshold, metrics
pyproject.toml / requirements.txt / Dockerfile
```

Reproduce the whole chain in four commands: `pip install -r requirements.txt`, then `python scripts/generate_data.py`, `python scripts/train.py`, `python scripts/evaluate.py`. Optional extras: `python scripts/tune.py`, `python scripts/regression_demo.py`, `python scripts/drift_demo.py`, `python -m pytest tests/ -q`.
