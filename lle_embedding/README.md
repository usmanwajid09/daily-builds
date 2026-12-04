# lle_embedding

**Locally Linear Embedding (LLE)** from scratch (Roweis & Saul, 2000),
numpy only — a nonlinear dimensionality-reduction method that unrolls
curved manifolds such as the Swiss roll or S-curve.

## What it does

1. **k-nearest neighbours** (`k_nearest_neighbours`): exact neighbour
   search from the pairwise distance matrix.
2. **Reconstruction weights** (`reconstruction_weights`): for each
   point, the weights over its neighbours that best rebuild it,
   `min ||x_i − Σ w_ij x_j||²` subject to `Σ w_ij = 1`, solved via the
   local Gram matrix with trace regularisation so it always works
   (including when `k` exceeds the ambient dimension).
3. **Embedding** (`lle`): builds `M = (I − W)ᵀ(I − W)` and takes the
   eigenvectors for the smallest non-zero eigenvalues — the embedding
   in which the same weights reconstruct the points best.
4. **Evaluation** (`neighbour_preservation`): fraction of each point's
   k nearest neighbours in the original space that stay neighbours in
   the embedding (chance level ≈ k/(n−1)).

## How to run

```bash
python lle_embedding/demo.py
python -m pytest tests/test_lle_embedding.py -v
```

## Example output

```
S-curve data: (500, 3) (500 points on a curved 2-D sheet in 3-D)
Relative reconstruction error with k=12 weights: 0.0031
Embedding: (500, 2); smallest eigenvalues: [-3.913880e-16, 2.126205e-09, 5.004152e-07]
Embedding column norms: [1. 1.]
Neighbour preservation (k=10): 0.509 (chance level: 0.020)
First 5 embedded points:
  [+0.032, -0.001]
  ...
```

## Notes

- `n_components` must be smaller than both `n` and the input dimension;
  `k` must be smaller than `n`. Violations raise `ValueError`.
- The embedding is defined up to sign and rotation, as with any
  eigendecomposition method.
