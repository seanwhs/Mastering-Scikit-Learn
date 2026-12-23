## Appendix C - Troubleshooting Guide

**Symptoms, causes and fixes**
| Symptom | Likely cause | Fix |
| --- | --- | --- |
| ValueError: A given column is not a column of the dataframe | Feature list disagrees with the frame (renamed/dropped column, or target left in features) | Import the lists from settings.py; never hand-type column names in scripts |
| Could not convert string to float: 'Engineering' | Categorical column reached a numeric transformer | Check the ColumnTransformer routes: categoricals must go to the one-hot branch |
| Validation AUC far above test AUC | Leakage (see the catalogue in 10.1) or selection on the test fold | Refit preprocessing inside the pipeline; score the test fold once; deduplicate by entity |
| Duplicated rows in train and test | Entity-level duplicates before splitting | drop_duplicates / group split by employee_id before train_test_split |
| KNN score near random | Features not scaled | Keep StandardScaler inside the numeric pipeline (it already is - do not bypass it) |
| LogisticRegression ConvergenceWarning | Unscaled features or too few iterations | Scaling handles most cases; raise max_iter to 1000+ |
| FastAPI 503 on /predict | Artifact missing at startup | Run scripts/train.py (then scripts/evaluate.py) before launching uvicorn |
| PSI alarm on a feature you never changed | Upstream schema change or new category | Open the PSI-by-feature report; compare against the metadata sidecar's feature list |
| pytest cannot import attritionguard | Ran pytest from the wrong directory or venv inactive | Run from the project root with the venv active; tests add the root to sys.path |
| Different numbers than the book | Different sklearn version or unseeded run | Pin scikit-learn>=1.5, keep random_state=42 everywhere, rerun the four commands in order |
