# Fuzzy C-Means Clustering (from scratch)

Soft clustering where every point belongs to every cluster with a
membership degree in [0, 1] (rows sum to 1), instead of one hard label.

## How it works

Alternating optimisation of the fuzzy objective
`J = sum_i sum_j u_ij^m * ||x_i - c_j||^2`:

1. Initialise the membership matrix `U` randomly (rows normalised to 1).
2. Update centres: `c_j = sum_i u_ij^m x_i / sum_i u_ij^m`.
3. Update memberships: `u_ij = 1 / sum_k (d_ij / d_ik)^(2/(m-1))`.
4. Repeat until the objective changes by less than `tol`.

The fuzzifier `m > 1` (typically 2.0) controls softness: `m -> 1` recovers
hard k-means; larger `m` spreads membership across clusters. A point
sitting exactly on a centre gets membership 1 there.

Cluster validity is reported with the **partition coefficient**
`PC = mean_i sum_j u_ij^2` (in [1/k, 1]; closer to 1 = crisper) and the
**partition entropy** (in [0, log k]; closer to 0 = crisper).

## Usage

```bash
python fuzzy_cmeans/demo.py
pytest tests/test_fuzzy_cmeans.py
```

## Example output

```
Samples: 150, clusters: 3, fuzzifier m=2.0, iterations: 10
Objective (fuzzy within-cluster SS): 139.27
Partition coefficient: 0.871 (1/k=0.333 worst, 1.0 crisp)
Partition entropy: 0.275
Best-permutation label accuracy: 1.000
Cluster centres:
  cluster 0: (0.03, -0.05)
  cluster 1: (5.02, 1.01)
  cluster 2: (1.98, 4.97)
Membership of borderline point [2.5, 0.5]: [0.139, 0.435, 0.426]
```

Only numpy and the Python standard library are used.
