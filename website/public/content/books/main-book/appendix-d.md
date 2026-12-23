## Appendix D - Glossary

**Every term used in this book, defined once**
| Term | Definition |
| --- | --- |
| Artifact | The serialized fitted pipeline (joblib file) plus its metadata sidecar; the unit you version and ship |
| AUC | Area under the ROC curve; probability a random positive outranks a random negative; 0.5 = coin flip |
| Bagging | Training many models on bootstrap resamples and averaging; variance reduction (random forests) |
| Boosting | Training models sequentially, each correcting the ensemble's residual errors (HistGradientBoosting) |
| ColumnTransformer | Routes columns to different preprocessing branches; remainder='drop' keeps extras out |
| Cross-validation | Splitting the training set into k folds, validating on each in turn; a stable score with a wobble estimate |
| Data leakage | Information outside the training fold influencing the model or its score; inflates offline metrics |
| Drift | Live data moving away from the training distribution; detected with PSI |
| Estimator | Any scikit-learn object with fit/predict; the uniform API that makes everything composable |
| F1 | Harmonic mean of precision and recall; one number that punishes either extreme |
| Hyperparameter | A setting chosen before learning (C, max_depth, n_estimators) - the search space of tuning |
| Imputation | Replacing missing values with computed substitutes, fitted on training data only |
| One-hot encoding | Turning categories into 0/1 columns; handle_unknown='ignore' keeps live surprises safe |
| Permutation importance | Score drop when one feature is shuffled on held-out data; honest, model-agnostic importance |
| Pipeline | Chained preprocessing + model in one object; one fit call; leakage prevention by construction |
| Precision / Recall | Flagged-and-correct share / caught-share of true positives; the retention see-saw |
| PSI | Population Stability Index; drift alarm with thresholds 0.10 (warning) and 0.25 (action) |
| Residual | Actual minus predicted in regression; structure in residuals is the model's confession |
| ROC curve | True-positive rate vs false-positive rate across thresholds |
| Sidecar | metadata.json beside the artifact: version, features, threshold, metrics, seed |
| Silhouette | Cluster quality score from -1 to 1 comparing intra- vs nearest-other-cluster distance |
| StratifiedKFold | Cross-validation that preserves class proportions in every fold |
| Threshold | The probability cutoff turning predictions into decisions; a business choice, swept on validation |
