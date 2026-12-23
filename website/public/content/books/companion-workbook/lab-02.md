## Lab 2 - Config and Data: Build the Messy Dataset

## Objectives

Extend the deterministic generator with a new feature that plausibly affects attrition, inject missingness deliberately, and add a quality gate that refuses to write data violating the contract. Chapters 1-2 are the reference.

## Task 2.1 - Extend the generator

Add a column `team_size` (integer, 3-40, correlated with job_level: leads and principals lead bigger teams) and give it a real role in the target: each extra 10 team members adds a small bump to the attrition logit (+0.06 per 10 above 10 members). Keep everything else identical so your numbers stay comparable. Then regenerate and confirm the attrition rate stays between 18% and 21% - if it jumps, your coefficient is too strong.

**PYTHON - Starter - where your changes go**
```python
# In generate_employees(), after commute_km is created:
# team_size = ... your code: depends on level_idx, with noise, clipped 3-40
# Then in the logit:  + 0.06 * np.maximum(0.0, (team_size - 10) / 10.0)
# And add "team_size" to the DataFrame AND to settings.numeric_features
```

## Task 2.2 - Write the quality gate

Add a `check_contract(df)` function to `scripts/generate_data.py` that raises `ValueError` unless: row count is exactly `SETTINGS.n_employees`; every settings feature column exists; the target is only 0/1; numeric missingness is below 15%; there are no duplicate employee_ids. Call it before writing the CSV. Run with a deliberately broken contract once (e.g. duplicate an id) and see it fail loudly.

## Task 2.3 - The report

Regenerate and record: attrition rate, per-column missingness, and the mean `team_size` per job level. Your numbers should be reproducible on every rerun - that is the point of the seed.

> **YOUR REGENERATED REPORT**
>
> 1. ________________________________
> 2. ________________________________
> 3. ________________________________
> 4. ________________________________
> 5. ________________________________

## Self-assessment rubric

**Score 0 / 1 / 2 per line; 8+ proceed.**
| Criterion | 0 | 1 | 2 |
| --- | --- | --- | --- |
| team_size is deterministic and level-correlated | random | correlated | correlated + clipped + reproducible |
| Attrition rate stays 18-21% after the change | way off | near | within band |
| Quality gate raises on violations | absent | partial checks | all five checks |
| Report is written down and reproducible | not saved | saved | saved + reruns identical |

**Lab 2 exit checklist**

- [ ] Generator extended; contract updated in settings.py
- [ ] check_contract implemented and demonstrated failing once
- [ ] Regenerated report recorded (rate, missingness, team means)
- [ ] git diff reviewed: only generator, settings and script changed
