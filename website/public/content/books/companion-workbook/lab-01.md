## Lab 1 - Architecture: Draw Your System

## Objectives

Pick a prediction problem from your own work or imagination, and map it onto the six-layer model from Chapter 1 before writing any code. The habit this lab builds: architects sketch the data flow first, because every later bug is cheaper to prevent than to debug.

## Task 1.1 - Choose your problem (write it down)

State the problem in one sentence with a concrete target column and decision: "Predict ______ so that ______ can ______ by ______". Then answer the four questions in writing: What is the target? Why does it matter in money or minutes? When would this model be used in a real workflow? How would a wrong prediction hurt?

> **YOUR PROBLEM STATEMENT**
>
> 1. ________________________________
> 2. ________________________________
> 3. ________________________________
> 4. ________________________________

## Task 1.2 - The six-layer worksheet

**Fill one row per layer; the AttritionGuard example column is filled as a worked sample.**
| Layer (22%) | Your plan (write here) (44%) | AttritionGuard example (34%) |
| --- | --- | --- |
| 1. Data |  | employees.csv, 1,200 synthetic rows, generated with seed 42 |
| 2. Contracts & validation |  | settings.py column contract; pydantic request model at the API |
| 3. Feature pipeline |  | ColumnTransformer: median-impute + scale numerics; mode-impute + one-hot categoricals |
| 4. Model layer |  | Factory of 5 candidates; random forest won validation |
| 5. Evaluation |  | Stratified 5-fold CV; val AUC 0.7869; test AUC 0.8045 once |
| 6. Serving & monitoring |  | FastAPI /predict with versioned responses; PSI alarms at 0.10/0.25 |

## Task 1.3 - The failure rehearsal

For each of three layers of your system, write the most likely failure and the layer that catches it. Example: "new department name at serving time - caught by layer 2's validation as 422". If a failure has no catching layer, that is your first design to-do.

> **FAILURE REHEARSAL**
>
> 1. ________________________________
> 2. ________________________________
> 3. ________________________________
> 4. ________________________________

## Self-assessment rubric

**Score each line 0 (no), 1 (partly), 2 (yes) - 8+ means proceed.**
| Criterion | 0 | 1 | 2 |
| --- | --- | --- | --- |
| Problem has a measurable target and a decision | vague | one of the two | both |
| Every layer has a concrete plan, not a buzzword | generic | half concrete | all concrete |
| Validation happens at a named boundary | none | mentioned | named mechanism |
| You can state what a wrong prediction costs | unknown | rough guess | quantified or scoped |

**Lab 1 exit checklist**

- [ ] Problem statement written with target, owner and decision
- [ ] Six-layer worksheet filled with no empty rows
- [ ] Three failures rehearsed, each mapped to a catching layer
- [ ] One sentence added to your notes: the metric you will optimise and why
