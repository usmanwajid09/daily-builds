# Kernel k-means, from scratch

Lloyd's algorithm lifted into a kernel feature space. Centroids there
are never formed explicitly: the squared distance from point `i` to
cluster `C`'s centroid expands into kernel terms only,

```
d(i, C) = K_ii - (2/|C|) * sum_{j in C} K_ij
               + (1/|C|^2) * sum_{j,l in C} K_jl
```

so assignment and inertia need just the kernel matrix. With an RBF
kernel this clusters along the data manifold and separates shapes
plain k-means cannot (concentric rings, moons). Linear and polynomial
kernels are included; a precomputed kernel matrix can be passed
directly (`kernel="precomputed"`), in which case `predict` on new
points is impossible and raises — use `fit_predict` on the full
matrix. Empty clusters are repaired with the worst-served point.

## Usage

```python
from kernel_kmeans import KernelKMeans

km = KernelKMeans(n_clusters=2, kernel="rbf", gamma=0.5,
                  n_init=4, random_state=0).fit(X)
km.labels_, km.inertia_, km.cluster_sizes_
km.predict(X_new)

KernelKMeans(2, kernel="precomputed").fit_predict(K)
```

## Run

```bash
python -m kernel_kmeans.demo
python -m pytest tests/test_kernel_kmeans.py -q
```

The demo clusters concentric rings and compares purity for the linear
vs RBF kernel.
