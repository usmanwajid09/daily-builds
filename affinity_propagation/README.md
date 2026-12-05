# Affinity Propagation Clustering (from scratch)

Message-passing clustering that discovers the number of clusters itself
— no `k` to choose. Every point is a candidate exemplar; points vote
for each other until a set of exemplars emerges.

## How it works

Similarity is negative squared Euclidean distance, `s(i,k) = -||x_i - x_k||^2`.
The *preference* `s(k,k)` (default: median similarity) controls how many
clusters form — lower preference means fewer clusters. Two messages are
updated each iteration (damped to avoid oscillation):

- **Responsibility** `r(i,k) = s(i,k) - max_{k' != k} (a(i,k') + s(i,k'))` —
  how well-suited `k` is to be `i`'s exemplar versus the best alternative.
- **Availability** `a(i,k) = min(0, r(k,k) + sum_{i' not in {i,k}} max(0, r(i',k)))` —
  how appropriate it would be for `i` to pick `k`, given other points'
  support for `k`.

A point `k` is an exemplar when `r(k,k) + a(k,k) > 0`. Iteration stops
when the exemplar set is unchanged for `convergence_iter` rounds.
Each point is then assigned to its most similar exemplar.

## Usage

```bash
python affinity_propagation/demo.py
pytest tests/test_affinity_propagation.py
```

## Example output

```
Samples: 120, iterations: 34
Clusters discovered: 3 (exemplars at indices [0, 5, 68])
Cluster sizes: [40, 40, 40]
Best-permutation label accuracy: 1.000
```

Note: `predict()` on new data is intentionally unsupported — exemplars
are defined only for the fitted points (same limitation as scikit-learn).
With an extremely low preference and low damping the messages can
oscillate instead of converging; the run then stops at `max_iter` with
whatever exemplar set it reached — raise `damping` towards 0.9 if that
happens.

Only numpy and the Python standard library are used.
