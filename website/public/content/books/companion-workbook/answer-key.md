## Answer Key - Worked Solutions

## How to use this key

Solutions are complete and runnable, not hints. Where numbers appear, they come from a real run on the seeded dataset (seed 42, scikit-learn 1.5.2) - your numbers should match to four decimals when the lab says so, and be close-but-may-differ where an exercise allows design freedom.

## Answer 2.1 - Extended generator

**PYTHON - team_size in generate_employees()**
```python
# after commute_km is created:
team_size = np.clip(
    4 + level_idx * 7 + rng.integers(0, 6, size=n), 3, 40).astype(int)

# in the logit, add:
    + 0.06 * np.maximum(0.0, (team_size - 10) / 10.0)

# add to the DataFrame dict:
    "team_size": team_size,
```

And in `settings.py`: add `"team_size"` to `numeric_features`. Seeded-run effect: attrition rate moves from 19.1% to about 20.4% - inside the 18-21% band, so the coefficient passes the sanity check. Mean team size by level (real run): Junior ~6.3, Associate ~13.0, Senior ~20.3, Lead ~26.6, Principal ~34.4.

## Answer 2.2 - The quality gate

**PYTHON - check_contract(df)**
```python
def check_contract(df):
    if len(df) != SETTINGS.n_employees:
        raise ValueError(f"row count {len(df)} != contract {SETTINGS.n_employees}")
    missing_cols = [c for c in SETTINGS.features + (SETTINGS.target_column,)
                    if c not in df.columns]
    if missing_cols:
        raise ValueError(f"contract columns missing: {missing_cols}")
    if not set(df[SETTINGS.target_column].unique()) <= {0, 1}:
        raise ValueError("target must be 0/1")
    numeric = [c for c in SETTINGS.numeric_features]
    too_missing = {c: df[c].isna().mean() for c in numeric + ["team_size"]
                   if df[c].isna().mean() > 0.15}
    if too_missing:
        raise ValueError(f"missingness above 15%: {too_missing}")
    if df[SETTINGS.id_column].duplicated().any():
        raise ValueError("duplicate employee_id values found")
```

## Answer 3.1 - The three leaks

1. **Line (b): the target rides along in X.** `df.drop(columns=["employee_id"])` keeps `attrition` inside the feature matrix - the model learns to echo the answer. Kind: target-in-features. Fix: select features explicitly from `SETTINGS.features` (or drop both `employee_id` and `attrition`).
2. **Line (c): imputation fitted on ALL rows before the split.** `X.fillna(X.mean(...))` computes means including the test rows, so test information enters training. Kind: whole-dataset statistic. Fix: impute inside the pipeline, fitted on train only.
3. **Line (d): the scaler fitted on ALL rows.** `StandardScaler().fit(X)` - same crime as (c) with different clothes: train and test means/variances are entangled before the model ever sees a fold. Kind: whole-dataset statistic. Fix: `StandardScaler` inside the pipeline.

**PYTHON - The fixed version**
```python
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from attritionguard.preprocessing import build_pipeline
from attritionguard.settings import SETTINGS

df = pd.read_csv(SETTINGS.data_file).drop_duplicates()
X = df[list(SETTINGS.features)]          # explicit, target-free selection
y = df[SETTINGS.target_column]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

pipe = build_pipeline(LogisticRegression(max_iter=1000, random_state=42))
pipe.fit(X_train, y_train)               # impute + scale + fit, train only
auc = roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1])
print("fixed test AUC:", round(auc, 4))
```

Seeded-run verdict: the leaking one-liner (`model.score`) printed about **0.81** accuracy-equivalent while mixing crimes; the fixed pipeline prints **fixed test AUC: 0.8082** on its 80/20 split (a different split from train.py's 60/20/20, so the number differs - that is expected and worth saying). The verdict sentence to write: the leaking score cannot be trusted in either direction because train and test statistics are entangled, so the score no longer estimates performance on unseen data.

## Answer 4.1 - Comparison table (seeded run)

**Real numbers from scripts/train.py (seed 42)**
| Model | CV-AUC mean | CV-AUC std | Val-AUC |
| --- | --- | --- | --- |
| logistic_regression | 0.7870 | 0.0573 | 0.7574 |
| knn | 0.7258 | 0.0783 | 0.7445 |
| decision_tree | 0.6455 | 0.0705 | 0.6300 |
| random_forest | 0.7385 | 0.0531 | 0.7869 |
| hist_gradient_boosting | 0.7018 | 0.0606 | 0.7547 |

Verdicts to aim for: LR - honest baseline, small gap between CV and val; KNN - unstable, distance metrics suffer on mixed scales; tree - underfits, worst of both worlds here; forest - best validation, moderate CV; HistGB - mid, starved of data at n=720.

## Answer 4.2 - The budget threshold

The mechanics: rank the 240 validation employees by predicted probability, take the top 80, count how many are true leavers at each candidate threshold. On the seeded run the top-80 cut lands at a threshold of about **0.18** (the 80th-highest validation probability), catching roughly **30 of the 46** validation leavers. Compare with the F1-optimal 0.32 (calls ~60 people, catches ~25). Two-sentence comparison: the budget threshold maximises *coverage per call*, the F1 threshold maximises *balance*; when the call capacity is fixed and the cost of a miss is high, the budget rule is the business answer, and F1 is the fallback when call capacity is elastic.

## Answer 5.1 - Regression scorecard (seeded run)

**Real numbers from scripts/regression_demo.py**
| Model | CV-R2 | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- |
| linear_regression | 0.9693 | 334.6 | 427.3 | 0.9703 |
| ridge | 0.9586 | 381.9 | 503.2 | 0.9588 |
| lasso | 0.9693 | 345.1 | 443.8 | 0.9679 |
| random_forest_regressor | 0.9667 | 344.8 | 438.4 | 0.9687 |

## Answer 5.2 - Residual hunt

**PYTHON - Both diagnostics, complete**
```python
residuals = y_test.to_numpy() - lin.predict(X_test)
diag = X_test.copy()
diag["residual"] = residuals
print(diag.groupby("job_level")["residual"].agg(["mean", "count"]).round(1))

import matplotlib.pyplot as plt
plt.scatter(lin.predict(X_test), residuals, alpha=0.5)
plt.axhline(0, color="grey", ls="--")
plt.xlabel("predicted income"); plt.ylabel("residual")
plt.title("Residuals vs predicted - look for funnels, not just noise")
plt.show()
```

Seeded-run reading: mean residuals per level hover within about ±$120 with no level structurally over- or under-charged beyond noise (counts ~47-50 per level), and the residual-vs-predicted scatter shows no strong funnel - mildly wider spread at the highest incomes, which on real data would justify a log-transform of the target. Verdict template: "no systematic level bias detected; mild variance growth at the top of the range; acceptable for benchmarking, not for individual settlements".

## Answer 6.1 - The C curve (seeded run)

**OUTPUT - Real output**
```text
C=0.001    CV-AUC 0.8015
C=0.00316  CV-AUC 0.8012
C=0.01     CV-AUC 0.8007
C=0.0316   CV-AUC 0.7985
C=0.1      CV-AUC 0.7959
C=0.316    CV-AUC 0.7914
C=1        CV-AUC 0.7870
C=3.16     CV-AUC 0.7816
C=10       CV-AUC 0.7771
C=31.6     CV-AUC 0.7721
C=100      CV-AUC 0.7692
best C=0.001  AUC=0.8015
```

Reading: the curve is monotonically decreasing in C - strong regularisation helps this noisy 720-row fold - but the top is a plateau (0.8015 to 0.8007 across two orders of magnitude), so C deserves exactly one decimal of attention, not a hero search. The plateau is the answer to "how much precision does this knob deserve?".

## Answer 6.2 - The 60-fit budget

One defensible plan: `RandomizedSearchCV` over the forest with `n_iter=12`, 5 folds (60 fits exactly), keeping `max_depth` in `[6, 10, None]`, `min_samples_leaf` in `[1, 3, 5]`, and `n_estimators` in `[150, 300, 600]` - 3 x 3 x 3 = 27 candidate space, 12 samples covers it without exhaust. Widening choice: `min_samples_leaf`, because the observed best point (leaf=3, depth=6) sat at the regularisation edge, suggesting the regularisation dimension, not ensemble size, is where the win lives. (Any plan with exact arithmetic and a stated reason scores full marks.)

## Answer 6.3 - Learning-curve verdict

The train curve sits near the ceiling while validation plateaus well below it, with the gap persisting as data grows - that is **variance**: the diagnosis is more regularisation (the C curve agrees: smaller C helped), not more data. The validation curve still rising gently at the right edge says doubling the dataset would add a few tenths of a point, not a transformation - spend the money on features or regularisation first.

## Answer 7.1 - Voting ensemble (seeded run)

**PYTHON - Complete solution**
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

**OUTPUT - Real output**
```text
voting soft: CV-AUC 0.7629 (+/- 0.0572)  Val-AUC 0.7826
```

## Answer 7.2 - Committee vs members

**Seeded run: the committee did not win**
| Model | Val-AUC | Within 0.01 of best? |
| --- | --- | --- |
| logistic_regression | 0.7574 | no |
| random_forest | 0.7869 | best |
| hist_gradient_boosting | 0.7547 | no |
| soft voting (lr+rf+hgb) | 0.7826 | yes (0.0043 behind) |

Reading: the committee landed between its best and average member - the two weaker, correlated-with-each-other linear-ish voters diluted the forest's vote. Diversity reasoning: averaging helps when members disagree *usefully*; here LR and HistGB err in overlapping ways on the same hard rows, so the hedge cost little and gained little. Verdict: ship the forest; the committee's 0.0043 deficit does not buy enough robustness to justify 3x inference cost and a less interpretable decision path. Ship the committee only if your honest fear is the forest silently degrading on a distribution shift the linear voter would survive.

## Answer 8.1 - The k decision (seeded run)

**OUTPUT - Real sweep output**
```text
k=2  inertia=1620.3  silhouette=0.319
k=3  inertia=1029.5  silhouette=0.368
k=4  inertia= 813.2  silhouette=0.343
k=5  inertia= 673.9  silhouette=0.332
k=6  inertia= 578.2  silhouette=0.332
k=7  inertia= 498.1  silhouette=0.341
```

k=3: best silhouette (0.368) and the elbow in inertia bends there. Plain-language names for the seeded fit: cluster 0 = "steady contributors" (low overtime, high engagement), cluster 1 = "crunch risk" (high overtime, mid-to-low engagement), cluster 2 = "disengaged drifters" (low overtime, low engagement). Your names may differ in wording - they must differ in kind from a table of numbers.

## Answer 8.2 - The watchlist

Seeded run: `eps=0.28, min_samples=8` yields **1 dense cluster and 110 noise points** (9.2% of the data). At `eps=0.45` the noise collapses to a handful - the rule is radius-sensitive, which is exactly why the operational rule needs a second condition. Sampled noise rows tend to combine unusual overtime with unusual engagement (both tails). A defensible operational rule: *add to the watchlist if DBSCAN flags noise AND overtime_hours > 12 in the last month; review the list weekly, cap at 20 names*.

## Answer 8.3 - Reading the PCA picture

Seeded run prints roughly `[0.36, 0.21]` - PC1 carries ~36% of variance, PC2 ~21%, together ~57%. Reading: PC1 aligns with the seniority/income/tenure complex (career axis); PC2 aligns with the strain axis (overtime up, engagement down). Attrition is *not* linearly separable in this plane - the red and grey clouds overlap substantially - which is precisely why the supervised model (Chapter 4's forest) adds value beyond the picture: it finds the tilted separating surface that a 2-D variance projection does not expose.

## Answer 9.1 - The sidecar audit

From the shipped `artifacts/metadata.json` (seeded run): model family `random_forest`; threshold 0.32 (written by evaluate.py); trained on 960 rows (train + validation); sklearn version 1.5.2; features list is the nine-column contract. Before trusting it on a new department: nothing - the one-hot encoder will produce an all-zero block for an unseen department (`handle_unknown="ignore"`), the prediction is still *valid plumbing* but *untrained judgement* for that department, so the honest answer is to retrain with data that includes it, and until then treat those predictions as low-confidence.

## Answer 9.2 - The three responses

**OUTPUT - What you should have seen**
```text
# 1. /health
{"status":"ready","model_version":"attrition-...","sklearn_project_version":"1.0.0"}

# 2. /predict (valid)
{"attrition_prediction":1,"attrition_probability":0.7412,
 "decision_threshold":0.32,"model_version":"attrition-..."}

# 3. /predict (unknown department)
{"detail":[{"type":"literal_error","loc":["body","department"],
 "msg":"Input should be 'Engineering', 'Sales', 'Customer Support',
        'Finance', 'Operations' or 'People Ops'",...}]}
```

Why 422 beats a silent zero-encoding: the boundary rejection keeps the world outside the contract *visible* - it becomes a metric (count of 422s by field), an alert, and a conversation with HR about the new department, instead of a confident prediction the model was never trained to make. Fail closed at the boundary; degrade gracefully inside.

## Answer 9.3 - The drift call

Seeded run: month 3 crosses the action line at **PSI 2.887**, worst feature `overtime_hours`, second `engagement_score`; the mean predicted probability climbed from 0.207 (month 1) to 0.362 (month 3) - the drift is already moving decisions, not just distributions. Before recommending a retrain, check the two benign explanations: (1) a data-quality incident (is overtime genuinely up or is the logging unit wrong?); (2) a deliberate business change (a crunch policy) that makes the *training definition* stale rather than the world wrong. Call: **investigate first, retrain this week if confirmed real** - waiting a month means serving a model whose calibration you can already see is drifting, and the retrain loop is four commands.

## Answer 10.1 - Target choice and its leak

Either target is sanctioned; the marks are for the leak sentence. Overtime risk: predicting `overtime_hours > 8` requires removing `overtime_hours` from the feature list *and* from the imputer's numeric list - the strongest predictor of a column is the column. Engagement band: same logic, `engagement_score` must leave the features, and because it is 4.6% missing, decide explicitly whether missing means Low, High or a third bucket - that choice is a modelling statement, not a technicality.

## Answer 10.2 - A reference solution (overtime_risk)

**PYTHON - The full honest loop, compact but complete**
```python
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     train_test_split)
from attritionguard.preprocessing import build_pipeline
from attritionguard.settings import SETTINGS

df = pd.read_csv(SETTINGS.data_file)
df["overtime_risk"] = np.where(df["overtime_hours"].isna(), 0,
                               (df["overtime_hours"] > 8).astype(int))
y = df["overtime_risk"]
features = [f for f in SETTINGS.features if f != "overtime_hours"]
X = df[list(features)]

X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4,
                                            stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.5,
                                                stratify=y_tmp, random_state=42)

cv = StratifiedKFold(5, shuffle=True, random_state=42)
scores = {}
for name in ["logistic_regression", "random_forest", "hist_gradient_boosting"]:
    from attritionguard.models import make_model
    pipe = build_pipeline(make_model(name),
                          numeric_features=[f for f in SETTINGS.numeric_features
                                            if f != "overtime_hours"])
    m = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc")
    scores[name] = (m.mean(), m.std())
    print(f"{name:24s} CV-AUC {m.mean():.4f} (+/- {m.std():.4f})")

winner = max(scores, key=lambda k: scores[k][0])
from attritionguard.models import make_model
pipe = build_pipeline(make_model(winner),
                      numeric_features=[f for f in SETTINGS.numeric_features
                                        if f != "overtime_hours"])
pipe.fit(X_tr, y_tr)
val_probs = pipe.predict_proba(X_val)[:, 1]

thresholds = np.linspace(0.05, 0.95, 91)
f1s = [f1_score(y_val, (val_probs >= t).astype(int)) for t in thresholds]
threshold = float(thresholds[int(np.argmax(f1s))])

import joblib
X_full = pd.concat([X_tr, X_val]); y_full = pd.concat([y_tr, y_val])
pipe.fit(X_full, y_full)
joblib.dump(pipe, "artifacts/overtime_risk.joblib")

test_probs = pipe.predict_proba(X_test)[:, 1]     # the envelope opens here
test_preds = (test_probs >= threshold).astype(int)
print("winner:", winner, "| threshold:", round(threshold, 2))
print("test AUC:", round(roc_auc_score(y_test, test_probs), 4))
print("precision:", round(precision_score(y_test, test_preds), 4),
      "recall:", round(recall_score(y_test, test_preds), 4),
      "f1:", round(f1_score(y_test, test_preds), 4))
print(confusion_matrix(y_test, test_preds))

sidecar = {"version": "overtime-risk-1.0.0", "model": winner,
           "threshold": round(threshold, 4),
           "features": list(features), "target": "overtime_risk",
           "seed": 42, "sklearn": "1.5.2"}
print(json.dumps(sidecar, indent=2))
```

Seeded-run shape of the result (your exact CM will differ by target choice): overtime risk is *harder* than attrition - CV AUCs land in the 0.72-0.78 band and the winner is usually the forest again, with test AUC near 0.76 and recall around 0.45-0.55 at the F1 threshold. A weaker score than the attrition model is the *correct* outcome - overtime is noisier than attrition - and saying so plainly in the model card is the distinction-level move.

## Answer 10.3 - The audit questions

Model answers: columns come from the generator plus one engineered target, documented in settings and the data dictionary; imputers, scalers and encoders were fitted inside the pipeline on the training fold (and the final refit on train+val); the metric is F1 at the swept threshold because the business trade-off is symmetric-ish in this scenario; an unseen category yields an all-zero encoding - legal plumbing, low-confidence prediction, and a retrain trigger if the category is real; every response carries the version string, and the sidecar's seed and sklearn version make the artifact auditable. Anything you answered "I think" to is now a named to-do.
