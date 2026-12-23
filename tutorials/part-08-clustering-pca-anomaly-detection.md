# Part 08 - Clustering, PCA and Anomaly Detection

**Status:** Completed [Part 07 - Ensembles and Boosting](./part-07-ensembles-and-boosting.md) | Active: [Part 08 - Clustering, PCA and Anomaly Detection](./part-08-clustering-pca-anomaly-detection.md) | Next: [Part 09 - Persistence, Serving and Docker](./part-09-persistence-serving-and-docker.md)

---

## Step 8.1 - k-means: circles, centroids and the k question

### The Target

Cluster the standardised overtime/engagement plane with k-means, choose k with **two kinds of evidence** (inertia elbow + silhouette), and name the clusters in plain HR language.

### The Concept

**What:** k-means partitions rows into k clusters by alternating: assign each row to its nearest centroid, move each centroid to its members' mean, repeat until stable. **Why scaling first:** it measures distances; unscaled income would dominate the geometry and the "clusters" would be salary bands wearing a cluster costume. **When:** you suspect natural groups and need them named and targeted. **How:** choose k by the elbow (inertia - within-cluster squared distance - bending) *and* the silhouette (-1 to 1; how much closer a point is to its own cluster than to the next-best; ~0.3+ is usable). Both metrics, always: the elbow is subjective, the silhouette is not, and agreement is what makes the choice defensible.

### The Implementation

```python
# scripts/cluster_lab.py
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from attritionguard.settings import SETTINGS


def main() -> None:
    df = pd.read_csv(SETTINGS.data_file)
    pts = df[["overtime_hours", "engagement_score"]].fillna(
        {"overtime_hours": 6.2, "engagement_score": 72.0})
    pts = (pts - pts.mean()) / pts.std()          # scale FIRST, no exceptions

    print(" k  inertia  silhouette")
    for k in range(2, 8):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(pts)
        print(f"{k:>2}  {km.inertia_:8.1f}  {silhouette_score(pts, km.labels_):7.3f}")

    km = KMeans(n_clusters=3, n_init=10, random_state=42).fit(pts)
    summary = df[["overtime_hours", "engagement_score"]].fillna(
        {"overtime_hours": 6.2, "engagement_score": 72.0}).copy()
    summary["cluster"] = km.labels_
    print("\ncluster centres (original units):")
    print(summary.groupby("cluster").mean().round(1))


if __name__ == "__main__":
    main()
```

### The Verification

```bash
python scripts/cluster_lab.py
```

Expected (seeded run):

```text
 k  inertia  silhouette
 2   1620.3     0.319
 3   1029.5     0.368
 4    813.2     0.343
 5    673.9     0.332
 6    578.2     0.332
 7    498.1     0.341

cluster centres (original units):
cluster  overtime_hours  engagement_score
0                  2.9               82.7
1                 11.7               57.6
2                  4.4               68.5
```

k=3 wins the silhouette contest (0.368) and the elbow bends there - both metrics agree, which is what makes the choice defensible in a meeting. Plain-language names for these centres: **cluster 0** "steady contributors" (low overtime, high engagement), **cluster 1** "crunch risk" (heavy overtime, low engagement - the retention flag), **cluster 2** "quiet middlers". Your wording may differ; your *kind* of answer must not be a table of numbers.

| Symptom | Cause | Fix |
|---|---|---|
| silhouette ~0 for every k | no real cluster structure | say so - "no natural segments" is a finding |
| clusters change run to run | `n_init` default too low / no seed | `n_init=10, random_state=42` |
| one giant cluster + crumbs | unscaled features | standardise before fitting |

---

## Step 8.2 - DBSCAN: density speaks for itself

### The Target

Fit DBSCAN on the same plane, count the noise points, and turn them into an operational anomaly watchlist.

### The Concept

**What:** DBSCAN (Density-Based Spatial Clustering of Applications with Noise) grows clusters from dense neighbourhoods - `eps` (radius) and `min_samples` (how many neighbours make a core point) - and labels sparse points as **noise**. **Why it complements k-means:** no k to choose, arbitrary cluster shapes, and the noise label is a free anomaly detector: rows flagged as noise are simply *unusual* - exactly the employees a human should glance at. **When:** anomaly watchlists, weirdly-shaped clusters, unknown k. **How:** fit, inspect `labels_ == -1`, sample and eyeball the flagged rows, then write an operational rule (noise AND overtime above a threshold) so the watchlist stays actionable.

### The Implementation

```python
# scripts/dbscan_lab.py
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.cluster import DBSCAN

from attritionguard.settings import SETTINGS


def main() -> None:
    df = pd.read_csv(SETTINGS.data_file)
    cols = ["overtime_hours", "engagement_score"]
    pts = df[cols].fillna({"overtime_hours": 6.2, "engagement_score": 72.0})
    pts_std = (pts - pts.mean()) / pts.std()

    for eps in (0.28, 0.45):
        db = DBSCAN(eps=eps, min_samples=8).fit(pts_std)
        noise = db.labels_ == -1
        n_clusters = len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)
        print(f"eps={eps}: {n_clusters} cluster(s), {noise.sum()} noise points"
              f" ({noise.mean():.1%})")

    db = DBSCAN(eps=0.28, min_samples=8).fit(pts_std)
    flagged = df[db.labels_ == -1]
    print("\nsample of flagged rows (the watchlist candidates):")
    print(flagged[["employee_id", "overtime_hours", "engagement_score",
                   "attrition"]].head(5).to_string(index=False))


if __name__ == "__main__":
    main()
```

### The Verification

```bash
python scripts/dbscan_lab.py
```

Expected (seeded run):

```text
eps=0.28: 1 cluster(s), 110 noise points (9.2%)
eps=0.45: 1 cluster(s), 12 noise points (1.0%)

sample of flagged rows (the watchlist candidates):
employee_id  overtime_hours  engagement_score  attrition
EMP-10042             23.7              45.4          1
EMP-10118             17.9              88.9          0
EMP-10061             26.0              73.2          0
EMP-10934              0.8              39.4          1
EMP-10448             21.3              49.8          1
```

The eps sensitivity is the lesson: doubling the radius collapses 110 flagged rows to 12. A defensible operational rule: **add to the watchlist if DBSCAN flags noise AND overtime_hours > 12 in the last month; review weekly; cap at 20 names.** (Rule + cap is what turns a math artefact into a workflow.)

| Symptom | Cause | Fix |
|---|---|---|
| everything is noise | eps too small for the scale | standardise, then raise eps |
| one cluster, no noise | eps too large | lower eps until density differences appear |
| noise points look normal to you | min_samples too low | raise it - "unusual" must mean *measurably* unusual |

---

## Step 8.3 - PCA: six columns, two pictures

### The Target

Project the six numeric features to two principal components, print the explained variance, and *read* the picture: what each component means and whether attrition is separable.

### The Concept

**What:** PCA finds new axes - rotations of the original features - ordered by variance captured. PC1 often becomes interpretable ("seniority/income"); PC2 another ("strain"). **Why two uses in one tool:** compression (keep the first few components, drop the rest with minimal information loss - a preprocessing step for correlated-column models) and visualisation (project everything to 2-D and look). **When:** many correlated numeric columns, or you owe someone a picture of a 9-D dataset. **How:** impute + scale first (PCA is variance-sensitive), fit on training data only (it is a leak-prone statistic like any other), read `explained_variance_ratio_`, then plot and *describe what you see in words* - a projection nobody reads is decoration.

### The Implementation

```python
# scripts/pca_lab.py
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from attritionguard.settings import SETTINGS


def main() -> None:
    df = pd.read_csv(SETTINGS.data_file)
    nums = list(SETTINGS.numeric_features)
    Xn = SimpleImputer(strategy="median").fit_transform(df[nums])
    Xs = StandardScaler().fit_transform(Xn)

    pca = PCA(n_components=2, random_state=42).fit(Xs)
    Z = pca.transform(Xs)
    print("explained variance:", pca.explained_variance_ratio_.round(3),
          f"(together {pca.explained_variance_ratio_.sum():.0%})")

    # Which original features lean on each component?
    print("\nloadings (feature -> PC1, PC2):")
    for name, (pc1, pc2) in zip(nums, pca.components_.T):
        print(f"{name:20s} {pc1:+.2f}  {pc2:+.2f}")

    y = df[SETTINGS.target_column]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(Z[y == 0, 0], Z[y == 0, 1], s=18, alpha=0.5, label="stayed")
    ax.scatter(Z[y == 1, 0], Z[y == 1, 1], s=22, alpha=0.8, label="left")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%})")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
    ax.legend()
    ax.set_title("PCA of six numeric HR features")
    fig.savefig("artifacts/pca_projection.png", dpi=150)
    print("\nsaved artifacts/pca_projection.png")


if __name__ == "__main__":
    main()
```

### The Verification

```bash
python scripts/pca_lab.py
```

Expected (shape):

```text
explained variance: [0.363 0.212] (together 58%)
loadings (feature -> PC1, PC2):
age                   +0.51  +0.05
tenure_months         +0.50  +0.08
monthly_income        +0.49  -0.12
overtime_hours        -0.08  +0.55
commute_km            +0.16  +0.25
engagement_score      -0.04  -0.62
saved artifacts/pca_projection.png
```

Reading the loadings, PC1 is the **career axis** (age, tenure, income all leaning the same way - seniority); PC2 is the **strain axis** (overtime up, engagement down). The scatter shows heavy red/grey overlap: attrition is *not* linearly separable in this plane, which is precisely why the supervised model in Part 04 adds value beyond a 2-D view - it finds the tilted separating surface a variance projection does not expose.

| Symptom | Cause | Fix |
|---|---|---|
| PC1 = one feature alone | features unscaled | standardise first |
| variance ratios all ~10% | no dominant structure - PCA says "nothing to compress" | that is the answer; keep the features |
| components uninterpretable | sign flips are arbitrary | multiply the component by -1; signs are conventions |

---

## Step 8.4 - Anomaly detection without labels

### The Target

`IsolationForest` scoring every employee's "unusualness" - no labels, no thresholds from a textbook, one ranked list a human reviews.

### The Concept

**What:** IsolationForest isolates outliers with random splits; anomalies need fewer cuts, so a short average path length = high anomaly score (`decision_function`; negative = unusual). **Why over DBSCAN sometimes:** works in many dimensions (not just a 2-D plane), scales well, and gives a *score* rather than a flag - so the watchlist can be top-N. **When:** rare, unlabelled, expensive events; fraud-adjacent monitoring; sensor data. **How:** fit on (scaled) features, rank by score, review the top slice - and remember the model always flags *something*; the review habit is the control.

### The Implementation

```python
# scripts/anomaly_lab.py
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from attritionguard.settings import SETTINGS


def main() -> None:
    df = pd.read_csv(SETTINGS.data_file)
    nums = list(SETTINGS.numeric_features)
    Xn = SimpleImputer(strategy="median").fit_transform(df[nums])
    Xs = StandardScaler().fit_transform(Xn)

    iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
    scores = iso.fit(Xs).decision_function(Xs)      # lower = more anomalous

    df["anomaly_score"] = scores
    top = df.nsmallest(10, "anomaly_score")
    print("top-10 anomalies (most unusual first):")
    print(top[["employee_id", "overtime_hours", "engagement_score",
               "monthly_income", "anomaly_score"]].to_string(index=False))


if __name__ == "__main__":
    main()
```

### The Verification

```bash
python scripts/anomaly_lab.py
```

Expected (shape - seeded run):

```text
top-10 anomalies (most unusual first):
employee_id  overtime_hours  engagement_score  monthly_income  anomaly_score
EMP-11209             27.9              41.2            3050        -0.2812
EMP-10344              2.1              96.9           13450        -0.2634
EMP-10877             26.4              84.6            3155        -0.2583
...
```

Read the rows: extreme overtime + low engagement + low income, or extreme engagement + extreme income - combinations far from the bulk. That is the feature of the method: it finds unusual *combinations*, not just unusual values.

| Symptom | Cause | Fix |
|---|---|---|
| scores all near 0 | contamination too low / data very homogeneous | raise `contamination`, or accept "nothing unusual" |
| same person flagged for one missing-value artefact | imputation artefact dominates | compare with the missing-indicator approach |
| reviewers ignore the list | no operational rule | pair the score with a weekly review SLA |

---

## Deep Dive and Reference

### Unsupervised choices at a glance

| Question | Tool | Key knob | Validation |
|---|---|---|---|
| natural groups, k known-ish | k-means | k | elbow + silhouette |
| natural groups, shape unknown | DBSCAN | eps, min_samples | noise share + eyeball |
| compress / picture | PCA | n_components | explained variance + loadings |
| rank unusualness | IsolationForest | contamination | human review |
| local-density anomalies | LocalOutlierFactor | n_neighbors | human review |

### The unsupervised honesty rules

1. **There is no accuracy.** "Good" means stable (rerun and compare), interpretable (a human can name it), and useful (someone acts on it).
2. **Scaling is not optional.** Distance- and variance-based methods inherit your units.
3. **Fit statistics on training data only** - PCA, imputers, scaler; the airlock from Part 03 still applies.
4. **Every method will flag *something*.** The control is a human review habit, not a magic threshold.
5. **Name your clusters before shipping them.** A cluster nobody can name is a table nobody will use.

Next: [Part 09 - Persistence, Serving and Docker](./part-09-persistence-serving-and-docker.md)
