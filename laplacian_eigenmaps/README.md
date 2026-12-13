# laplacian_eigenmaps

Laplacian Eigenmaps: build a symmetrised kNN graph with Gaussian weights,
form the symmetric normalised Laplacian `I - D^-1/2 W D^-1/2`, and embed
points with the eigenvectors of the smallest non-trivial eigenvalues
(the constant trivial eigenvector is skipped). Nearby points on the graph
stay nearby in the embedding, unrolling manifolds and separating clusters.

## Run

```bash
python laplacian_eigenmaps/demo.py
python -m pytest tests/test_laplacian_eigenmaps.py -q
```

## Example output

```
embedding shape: (180, 2)
eigenvalues used: [0. 0.]
cluster 0 embedding mean: [ 0.    -0.127] spread: 0.013
mean within-cluster distance:  0.029
mean between-cluster distance: 0.127
```

Within-cluster distances in the embedding are far smaller than
between-cluster distances, showing the clusters are cleanly separated.
