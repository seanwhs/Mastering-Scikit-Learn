## Lab 7 - Ensembles: Build a Voting Classifier

## Objectives

Assemble a soft-voting ensemble from three model families, measure whether the committee actually beats its members, and reason about when the answer is no. Chapter 7 is the reference.

## Task 7.1 - Assemble and measure

**PYTHON - Starter (complete the TODO lines - no, really complete them, that is the lab)**
```python
from sklearn.ensemble import VotingClassifier

voters = [
    ("lr",  build_pipeline(make_model("logistic_regression"))),
    ("rf",  build_pipeline(make_model("random_forest"))),
    ("hgb", build_pipeline(make_model("hist_gradient_boosting"))),
]
vot = VotingClassifier(voters, voting="soft")
cv_scores = cross_val_score(vot, X_tr, y_tr, cv=cv, scoring="roc_auc")
vot.fit(X_tr, y_tr)
val_auc = roc_auc_score(y_val, vot.predict_proba(X_val)[:, 1])
print(f"voting soft: CV-AUC {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})  Val-AUC {val_auc:.4f}")
```

## Task 7.2 - Committee vs members

Fill the comparison from your runs (member scores come from Lab 4's table; the voting line from Task 7.1). Then answer: did the committee beat every member on validation? If not, which member wins and what does that tell you about the diversity of the committee's opinions?

**Committee scorecard (fill from your runs; key quotes the seeded run).**
| Model (40%) | Val-AUC (30%) | Within 0.01 of best? (30%) |
| --- | --- | --- |
| logistic_regression |  |  |
| random_forest |  |  |
| hist_gradient_boosting |  |  |
| soft voting (lr+rf+hgb) |  |  |

## Task 7.3 - The verdict sentence

Write two sentences a tech lead could act on: when would you ship the voting ensemble despite a small loss to the forest, and what extra latency or interpretability cost would you be accepting? Reference the operations chapter if useful.

> **COMMITTEE VERDICT**
>
> 1. ________________________________
> 2. ________________________________
> 3. ________________________________

## Self-assessment rubric

**Score 0 / 1 / 2 per line; 8+ proceed.**
| Criterion | 0 | 1 | 2 |
| --- | --- | --- | --- |
| Voting ensemble runs end to end | errors | runs | runs + reproducible |
| Committee vs members measured fairly | unfair folds | same split | same CV + val |
| Diversity reasoning present | absent | vague | mechanism named |
| Shipping trade-off articulated | none | one side | both sides |

**Lab 7 exit checklist**

- [ ] VotingClassifier trained and scored
- [ ] Committee scorecard filled from real runs
- [ ] Diversity sentence written
- [ ] Ship / do-not-ship verdict written
