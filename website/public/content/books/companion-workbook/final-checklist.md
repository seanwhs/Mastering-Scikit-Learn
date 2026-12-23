## Final Checklist - Production Readiness

Run this once per model, per release. Every line traces back to a chapter; every line is verifiable in under a minute.

**Data and contracts**

- [ ] Feature list lives in settings.py, hand-typed column names appear nowhere
- [ ] Quality gate (rows, schema, missingness, duplicates) runs before every training
- [ ] Target definition documented, including how missingness was treated
- [ ] Deduplication by entity happened before any split

**Pipeline and training**

- [ ] All preprocessing inside Pipeline/ColumnTransformer, fitted on train only
- [ ] Cross-validation used for selection; validation picked the winner and threshold
- [ ] Test fold scored exactly once for this release
- [ ] Random seeds recorded; rerun reproduces the metrics

**Serving and monitoring**

- [ ] Artifact + sidecar versioned; sklearn version recorded
- [ ] Request schema validates ranges and allowed values; 422s are monitored
- [ ] Responses carry prediction, probability, threshold and version
- [ ] PSI monitor configured with warning 0.10 / action 0.25 and an on-call owner
- [ ] Retrain runbook exists (the four commands) and has been rehearsed once

**Responsibility**

- [ ] Fairness check computed per relevant subgroup for this release
- [ ] Protected attributes absent from the feature contract
- [ ] Every flagged person could be given a reason and a version number
- [ ] A rollback artifact from the previous release still exists and loads
