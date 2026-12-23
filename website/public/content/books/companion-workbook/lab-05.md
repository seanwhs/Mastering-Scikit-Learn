## Lab 5 - Regression: Price the Salary Line

## Objectives

Run the regression experiment from Chapter 5, record all three metrics, and hunt for structure in the residuals - the diagnostic habit that separates linear-model users from linear-model victims.

## Task 5.1 - Run and record

**BASH - Run**
```bash
python scripts/regression_demo.py
```

**Regression scorecard (fill from your run).**
| Model (32%) | CV-R2 (17%) | Test MAE (17%) | Test RMSE (17%) | Test R2 (17%) |
| --- | --- | --- | --- | --- |
| linear_regression |  |  |  |  |
| ridge |  |  |  |  |
| lasso |  |  |  |  |
| random_forest_regressor |  |  |  |  |

## Task 5.2 - The residual hunt

Extend `regression_demo.py` with two more diagnostics for the linear model: (a) the correlation between residuals and `job_level` is impossible (it is categorical) - instead compute the **mean residual per job level**; (b) plot residuals against predicted income (a scatter; fan shapes mean heteroscedasticity). Write one sentence per diagnostic: is the linear model leaving money on the table anywhere?

**PYTHON - Starter - mean residual per job level**
```python
residuals = y_test.to_numpy() - lin.predict(X_test)
diag = X_test.copy()
diag["residual"] = residuals
print(diag.groupby("job_level")["residual"].agg(["mean", "count"]).round(1))
```

## Task 5.3 - The interpretation

Your pay-equity colleague asks: "the model says this profile should earn $6,900 - can we use that in a review?". Write three sentences: what the model's MAE means for that use, why the generator's strong structure (income was built from level/age/tenure) inflates R-squared versus real-world data, and what extra evidence you would demand before using the number on a person.

> **YOUR INTERPRETATION**
>
> 1. ________________________________
> 2. ________________________________
> 3. ________________________________
> 4. ________________________________

## Self-assessment rubric

**Score 0 / 1 / 2 per line; 8+ proceed.**
| Criterion | 0 | 1 | 2 |
| --- | --- | --- | --- |
| Scorecard filled with real numbers | empty | partial | full |
| Two new diagnostics implemented | none | one | both |
| Each diagnostic gets a written verdict | none | one | both |
| Interpretation separates synthetic strength from real-world caution | confused | partly | clear |

**Lab 5 exit checklist**

- [ ] regression_demo.py run recorded in the scorecard
- [ ] Mean-residual-per-level diagnostic implemented and read
- [ ] Residual-vs-predicted scatter plotted and read
- [ ] Three-sentence interpretation written
