# diffusion_maps

Diffusion Maps (Coifman & Lafon): RBF affinity, alpha-normalisation
(`alpha=0.5` default), row-normalisation to a Markov transition matrix,
and an embedding from its leading eigenvectors scaled by `lambda**t` for
diffusion time `t`. Euclidean distance in the embedding approximates the
diffusion distance between points — small within a cluster, large between.

## Run

```bash
python diffusion_maps/demo.py
python -m pytest tests/test_diffusion_maps.py -q
```

## Example output

```
embedding shape: (120, 2)
eigenvalues: [0.6286 0.0163]
Markov row sums (first 3): [1. 1. 1.]
diffusion distance within cluster 0 (points 0,1):   0.0107
diffusion distance between clusters (points 0,60): 0.1144
```
