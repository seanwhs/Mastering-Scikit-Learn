## Lab 3 - Leak-Free Pipeline: Catch the Leak

## Objectives

Find and fix **three** leaks planted in the starter code below. This is the debugging challenge lab - the skill it builds (spotting leakage by reading code, not by waiting for bad production numbers) is worth more than any single algorithm.

## Task 3.1 - Read and annotate the starter code

![The three leaks below are all versions of this picture. Find them before they find your production score.](../../assets/cartoon-leak.png)

*Figure 1 - The three leaks below are all versions of this picture. Find them before they find your production score.*

Mark every line that leaks, say what leaks and why, then rewrite the snippet leak-free. Compare with the answer key only after a genuine attempt. The three leaks are all different kinds; none is exotic.

**PYTHON - Starter code - deliberately wrong (do not run in production!)**
```python
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/employees.csv")
df = df.drop_duplicates()                       # (a) ...

X = df.drop(columns=["employee_id"])            # (b) ...
y = df["attrition"]
X = X.fillna(X.mean(numeric_only=True))         # (c) ...

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

scaler = StandardScaler().fit(X)                # (d) ...
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000).fit(X_train_s, y_train)
print("test AUC:", model.score(X_test_s, y_test))
```

## Task 3.2 - Fix and prove

Rewrite the snippet using `build_pipeline` from Chapter 3 and stratified splits. Then add one pytest test to `tests/test_preprocessing.py` that fails if anyone ever moves imputation outside the pipeline: fit the pipeline, assert the imputer's `statistics_` equal the training medians (the test already exists in the suite - your job is to run the suite and confirm 10 tests pass).

> **YOUR LEAK NOTES (WHAT, WHERE, WHY)**
>
> 1. ________________________________
> 2. ________________________________
> 3. ________________________________
> 4. ________________________________

## Task 3.3 - Quantify the damage

Run the leaking version and the fixed version on the same data. Record both scores. The leaking version does not always win on a small synthetic dataset - but write down *why its score cannot be trusted either way*, in one sentence about what the statistic leaks.

> **LEAKING SCORE / FIXED SCORE / ONE-SENTENCE VERDICT**
>
> 1. ________________________________
> 2. ________________________________

## Self-assessment rubric

**Score 0 / 1 / 2 per line; 8+ proceed.**
| Criterion | 0 | 1 | 2 |
| --- | --- | --- | --- |
| All three leaks found and named by kind | 0-1 found | 2 found | 3 named precisely |
| Fixed version routes through Pipeline | manual | partial | full build_pipeline |
| Test suite extended and green | not run | ran, failing | all passing |
| Verdict sentence explains the mechanism | vague | partial | mechanism named |

**Lab 3 exit checklist**

- [ ] Three leaks annotated by kind (fill-order, column choice, split order)
- [ ] Leak-free rewrite committed
- [ ] pytest run: 10 tests passing
- [ ] Leaking vs fixed scores recorded with the verdict sentence
