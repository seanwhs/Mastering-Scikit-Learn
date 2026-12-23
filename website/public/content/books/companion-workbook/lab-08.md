## Lab 8 - Unsupervised: Cluster, Reduce, Flag

## Objectives

Choose k with evidence, produce a DBSCAN watchlist, and read the PCA projection like an analyst. Chapter 8 is the reference.

## Task 8.1 - The k decision

Run the k-sweep from Chapter 8 (k = 2..7, `n_init=10`, seed 42) on the standardised overtime/engagement plane. Record inertia and silhouette per k, circle the elbow, and commit to one k with one sentence of evidence. Then name your clusters in plain HR language (e.g. "high-overtime / mid-engagement crunchers").

> **K TABLE + NAMES**
>
> 1. ________________________________
> 2. ________________________________
> 3. ________________________________
> 4. ________________________________
> 5. ________________________________

## Task 8.2 - The DBSCAN watchlist

Fit DBSCAN with `eps=0.28, min_samples=8` on the same plane. How many noise points? Sample five of them, look up their rows in the DataFrame, and decide: would these five be worth a human's review time? Write the operational rule you would set for adding someone to the watchlist (e.g. noise AND overtime above X). Try `eps=0.45` once and note what happens to the noise count - sensitivity is the point.

> **WATCHLIST NOTES + EPS SENSITIVITY**
>
> 1. ________________________________
> 2. ________________________________
> 3. ________________________________
> 4. ________________________________

## Task 8.3 - Read the PCA picture

![The projection you are asked to read: two principal components of six numeric features, coloured by attrition.](../../assets/fig-pca.png)

*Figure 3 - The projection you are asked to read: two principal components of six numeric features, coloured by attrition.*

Produce the PCA projection from Chapter 8 with the two explained-variance percentages printed. Write three observations: what PC1 appears to represent, what PC2 appears to represent, and whether attrition looks separable in this plane - and therefore what the supervised model adds beyond a 2-D view.

> **PCA READING**
>
> 1. ________________________________
> 2. ________________________________
> 3. ________________________________

## Self-assessment rubric

**Score 0 / 1 / 2 per line; 8+ proceed.**
| Criterion | 0 | 1 | 2 |
| --- | --- | --- | --- |
| k chosen with two kinds of evidence | vibes | one metric | silhouette + elbow |
| Clusters named in business language | not named | technical | HR-plain names |
| DBSCAN watchlist rule is operational | none | vague | threshold stated |
| PCA components interpreted, not just printed | no reading | partial | both PC named |

**Lab 8 exit checklist**

- [ ] k-sweep table with elbow + silhouette circled
- [ ] Cluster names written
- [ ] DBSCAN noise count at two eps values + five-row review
- [ ] PCA read: PC1, PC2, separability verdict
