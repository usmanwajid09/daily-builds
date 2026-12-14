# PatchMatch Search

Approximate nearest-neighbour field (NNF) between two images, after
Barnes et al. (2009). Images are float arrays in `[0, 1]`, grayscale
`(H, W)` or RGB `(H, W, 3)` with matching channels. A patch is
identified by the `(y, x)` of its top-left corner; for patch size `p`
the NNF has shape `(H - p + 1, W - p + 1, 2)` and stores, for every
source patch position, the best-matching target patch position found.

## How it works

Good matches are coherent, so PatchMatch starts from random matches
and iterates: (1) *propagation* -- try each neighbour's match shifted
by one pixel, alternating forward and reverse scans; (2) *random
search* -- try candidates in windows of halving radius around the
current match. A candidate is kept only if its mean-squared patch
distance is smaller, so the mean distance never increases. This is a
teaching implementation with Python loops: keep images small
(~32x32 works well).

## Usage

```python
import numpy as np
from patchmatch_search.patchmatch_search import (
    mean_patch_distance, patchmatch, reconstruct)

rng = np.random.default_rng(0)
source = rng.random((24, 24))
target = rng.random((30, 30))
nnf = patchmatch(source, target, patch_size=5, iterations=5, seed=0)
print(mean_patch_distance(source, target, nnf, 5))
rebuilt = reconstruct(target, nnf, 5, source.shape)
```

Helpers: `patch_distance`, `mean_patch_distance`, `random_nnf`
(baseline), `reconstruct` (average matched target patches back into a
source-sized image).

## Run

```bash
python patchmatch_search/demo.py
python -m pytest tests/test_patchmatch_search.py -q
```
