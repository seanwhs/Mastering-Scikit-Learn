## Lab 9 - Production: Sidecar, Service and Drift

## Objectives

Read the artifact sidecar like an auditor, exercise the API contract, and make a drift decision from a real PSI report. Chapter 9 is the reference.

## Task 9.1 - Audit the sidecar

Open `artifacts/metadata.json` and answer in writing: which model family is serving, what threshold does it use, how many rows trained it, which sklearn version pinned it, and what would you check before trusting it on a new department?

## Task 9.2 - Exercise the contract

**BASH - Three requests every operator should have run once**
```bash
uvicorn attritionguard.service:app --port 8000 &

# 1. healthy?
curl -s localhost:8000/health

# 2. a valid prediction
curl -s localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"age":34,"department":"Engineering","job_level":"Senior","monthly_income":6900,
       "tenure_months":54,"overtime_hours":11.5,"commute_km":18.0,
       "engagement_score":58.0,"performance_rating":"Solid"}'

# 3. a violation - what comes back, and why is it a 422 and not a 500?
curl -s localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"age":34,"department":"Space Law","job_level":"Senior","monthly_income":6900,
       "tenure_months":54,"commute_km":18.0,"performance_rating":"Solid"}'
```

Record the three responses. For the third: the department is rejected by the pydantic Literal before it ever reaches the model. Write one sentence on why failing closed at the boundary is safer than an all-zero encoding for an unknown category.

## Task 9.3 - Make the drift call

![PSI across the three simulated months you are about to diagnose. Month 3 crosses the action line.](../../assets/fig-drift.png)

*Figure 4 - PSI across the three simulated months you are about to diagnose. Month 3 crosses the action line.*

Run `python scripts/drift_demo.py`. For month 3, read the PSI-by-feature report and answer: which feature crossed the action threshold, by how much, and what is the first thing you would check before recommending a retrain? Then state your call: retrain now, investigate first, or wait one month - and defend it in two sentences.

> **DRIFT DECISION MEMO**
>
> 1. ________________________________
> 2. ________________________________
> 3. ________________________________
> 4. ________________________________

## Self-assessment rubric

**Score 0 / 1 / 2 per line; 8+ proceed.**
| Criterion | 0 | 1 | 2 |
| --- | --- | --- | --- |
| Sidecar audit answers all five questions | none | partial | all five |
| API exercise shows healthy + prediction + 422 | not run | two of three | all three |
| Fail-closed reasoning articulated | absent | vague | mechanism named |
| Drift call is a decision with a defence | no call | call only | call + evidence |

**Lab 9 exit checklist**

- [ ] Sidecar questions answered in writing
- [ ] Three API responses recorded
- [ ] Fail-closed sentence written
- [ ] Month-3 drift call defended
