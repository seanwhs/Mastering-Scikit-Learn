## Lab 6 - Evaluation and Tuning: Search Smart

## Objectives

Build a validation curve yourself, then design a budgeted tuning plan for the forest. Chapter 6 is the reference.

## Task 6.1 - Build the validation curve

Run `python scripts/tune.py` first. Then reproduce the C-curve from Chapter 6 for logistic regression with `np.logspace(-3, 2, 11)` and 5-fold stratified CV, printing one line per C. Record the best C and its CV AUC, and mark where the curve flattens - the plateau tells you how much precision the C choice actually deserves.

**PYTHON - Starter**
```python
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score

cs = np.logspace(-3, 2, 11)
cv = StratifiedKFold(5, shuffle=True, random_state=42)
pipe = build_pipeline(make_model("logistic_regression"))
for c in cs:
    pipe.set_params(model__C=c)
    print(f"C={c:<8g} CV-AUC {cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring='roc_auc').mean():.4f}")
```

## Task 6.2 - The budget plan

You have compute for exactly 60 fits. Design a randomized search for the random forest: choose `n_iter`, the folds, and the sub-grid of `MODEL_GRIDS["random_forest"]` you would keep, so that no dimension is wasted. Write the budget arithmetic (n_iter x folds = 60) and one sentence on which parameter you would widen if you had 60 more fits, based on the output you saw.

> **BUDGET PLAN + ARITHMETIC**
>
> 1. ________________________________
> 2. ________________________________
> 3. ________________________________
> 4. ________________________________

## Task 6.3 - The learning curve verdict

Generate learning curves for logistic regression (as in the learning-curve figure in Chapter 6 of the book). Answer in two sentences: does the train/validation gap say "more data", "more regularisation", or "more model"? What does the shape of the validation curve at the right edge suggest about doubling the dataset?

> **LEARNING-CURVE VERDICT**
>
> 1. ________________________________
> 2. ________________________________
> 3. ________________________________

## Self-assessment rubric

**Score 0 / 1 / 2 per line; 8+ proceed.**
| Criterion | 0 | 1 | 2 |
| --- | --- | --- | --- |
| C-curve reproduced and best point recorded | not run | ran | ran + plateau noted |
| Budget arithmetic fits 60 fits exactly | over budget | close | exact + rationale |
| Widening choice justified by observed output | random | plausible | evidence-based |
| Learning-curve verdict names the diagnosis | vague | partial | bias/variance named |

**Lab 6 exit checklist**

- [ ] tune.py output recorded (grid + randomized)
- [ ] Validation curve over C printed and read
- [ ] 60-fit budget plan written with arithmetic
- [ ] Learning-curve verdict in two sentences
