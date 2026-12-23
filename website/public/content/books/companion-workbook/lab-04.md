## Lab 4 - Classification: Compare and Choose a Threshold

## Objectives

Run the full training script, read its table like a hiring panel, and defend a threshold against a concrete business scenario. Chapter 4 is the reference.

## Task 4.1 - Run and record

Run `python scripts/train.py` and `python scripts/evaluate.py`. Fill the table with the real numbers from your run. The figure below shows the shipped model's confusion matrix and the threshold see-saw you are about to reproduce.

![The confusion matrix at threshold 0.32 and the precision/recall/F1 curves - your Task 4.2 numbers live on these curves.](../../assets/fig-metrics.png)

*Figure 2 - The confusion matrix at threshold 0.32 and the precision/recall/F1 curves - your Task 4.2 numbers live on these curves.*

**Model comparison (fill from your run; key quotes the seeded run).**
| Model (28%) | CV-AUC mean (18%) | CV-AUC std (18%) | Val-AUC (18%) | Verdict in 5 words (18%) |
| --- | --- | --- | --- | --- |
| logistic_regression |  |  |  |  |
| knn |  |  |  |  |
| decision_tree |  |  |  |  |
| random_forest |  |  |  |  |
| hist_gradient_boosting |  |  |  |  |

## Task 4.2 - The business scenario

Your retention team can afford to call **80 employees per quarter**; a call costs $120 and is mildly annoying; a surprise resignation costs ~$30,000 in replacement. Using your model's validation probabilities: at which threshold do you catch the most leavers while calling at most 80 people per 240-row validation batch? Write the threshold, the expected calls, and the expected caught leavers. Then compare with the F1-optimal threshold and explain in two sentences when each choice is right.

> **THRESHOLD DEFENCE**
>
> 1. ________________________________
> 2. ________________________________
> 3. ________________________________
> 4. ________________________________
> 5. ________________________________

## Task 4.3 - Metrics translation drill

Translate your confusion matrix into three business sentences: one for a CFO (costs), one for an HR director (coverage), one for the analyst who will run the calls (what a flagged row means operationally).

> **THREE AUDIENCES**
>
> 1. ________________________________
> 2. ________________________________
> 3. ________________________________

## Self-assessment rubric

**Score 0 / 1 / 2 per line; 8+ proceed.**
| Criterion | 0 | 1 | 2 |
| --- | --- | --- | --- |
| Comparison table filled from a real run | invented | partial | real + verdicts |
| Threshold justified by the cost scenario | default 0.5 | mentioned costs | arithmetic shown |
| Confusion matrix translated for 3 audiences | one audience | two | three, concrete |
| CV std acknowledged in the verdict | ignored | quoted | reasoned about |

**Lab 4 exit checklist**

- [ ] train.py and evaluate.py run recorded
- [ ] Comparison table + verdicts written
- [ ] Budget-constrained threshold defended with arithmetic
- [ ] Three-audience translation done
