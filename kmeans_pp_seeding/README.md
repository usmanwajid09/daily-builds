# k-means++ seeding, from scratch

Lloyd's algorithm (assign each point to its nearest centre, move each
centre to its cluster mean, repeat) converges to a *local* optimum of
the inertia (sum of squared distances to the assigned centre), so the
starting centres matter. Uniform-random seeding often puts two centres
in one natural cluster and none in another.

k-means++ (Arthur & Vassilvitskii, 2007) seeds centres sequentially:
the first uniformly at random, each next one sampled from the data
with probability proportional to its squared distance to the nearest
centre already chosen. Seeds therefore spread out over the data, and
the expected inertia is within O(log k) of optimal before Lloyd's
algorithm even starts. Empty clusters during Lloyd iterations are
restarted at the currently worst-served point.

## Usage

```python
from kmeans_pp_seeding import KMeansPP, kmeans_plusplus_init

km = KMeansPP(n_clusters=5, init="k-means++", n_init=4,
              random_state=0).fit(X)
km.labels_, km.cluster_centers_, km.inertia_, km.n_iter_
km.predict(X_new)
```

`init="random"` gives plain random seeding for comparison.

## Run

```bash
python -m kmeans_pp_seeding.demo
python -m pytest tests/test_kmeans_pp_seeding.py -q
```

The demo runs both seedings over 50 seeds on five unequal blobs and
compares mean/median/worst final inertia.
