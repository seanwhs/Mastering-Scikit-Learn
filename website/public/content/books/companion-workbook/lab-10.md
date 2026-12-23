## Lab 10 - Capstone: Your Second Model

## Objectives

Run the entire honest loop on a target you choose, end to end, in one sitting. This lab is the exam that is also a template - the same loop transfers to any tabular problem you meet next.

## Task 10.1 - Choose the target

Two sanctioned choices: (a) **overtime_risk** - engineer a binary target `overtime_hours > 8` (treat missing as False) and predict it from the other features; (b) **engagement_band** - bin `engagement_score` into Low (<60) / High (>=60) and predict the band. Write your choice, the business story for it, and one leakage risk specific to it (hint: if you predict overtime, what must happen to overtime in the feature list?).

## Task 10.2 - The full loop

1. Split 60/20/20 stratified; the test fold goes in a sealed envelope (comment it out until step 6).
2. Build the pipeline through `build_pipeline` with the correct feature lists for your target.
3. Cross-validate at least three candidates with StratifiedKFold(5); record mean, std and val AUC.
4. Pick the winner on validation; sweep thresholds for F1; freeze the threshold.
5. Refit on train+validation; compute permutation importance on validation (not test).
6. Open the envelope: score the test fold exactly once; print the confusion matrix at your threshold.
7. Write the metadata sidecar by hand (even a dict printed to JSON) - version, features, threshold, metrics.
8. Write a five-sentence model card: purpose, data, metric, known limits, the drift you will monitor first.

## Task 10.3 - The honest debrief

Answer the five audit questions from Chapter 10.5 for your capstone in writing. Any "I think" answer is a to-do, not a failure - the point of the debrief is that you now know where the gaps are.

> **MODEL CARD (FIVE SENTENCES)**
>
> 1. ________________________________
> 2. ________________________________
> 3. ________________________________
> 4. ________________________________
> 5. ________________________________

## Self-assessment rubric

**Score 0 / 1 / 2 per line; 10+ is distinction.**
| Criterion | 0 | 1 | 2 |
| --- | --- | --- | --- |
| Target chosen with story + leakage risk named | random pick | story only | both |
| Test fold touched exactly once | peeked | mostly clean | sealed until final |
| Three candidates cross-validated honestly | one | two | three with std |
| Sidecar written and complete | none | partial | all fields |
| Model card could be read by a stakeholder | not written | jargon-heavy | plain and honest |

**Lab 10 exit checklist**

- [ ] Target choice with leakage risk named
- [ ] Full loop executed; test scored once
- [ ] Sidecar JSON written
- [ ] Model card (5 sentences) written
- [ ] Five audit questions answered
