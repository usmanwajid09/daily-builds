"""Demo: PatchMatch finding a shifted copy of an image inside another.

The source is a 24x24 crop of a random 30x30 canvas (values in [0, 1])
and the target is the whole canvas, so every source patch has an exact
match in the target at offset (+2, +3).  PatchMatch should drive the
mean patch distance from the random-initialisation level to ~0 and
reconstruct the source almost exactly.
"""

import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from patchmatch_search.patchmatch_search import (
    mean_patch_distance,
    patchmatch,
    random_nnf,
    reconstruct,
)

PATCH_SIZE = 5


def make_demo_data(seed=0):
    """Return (source, target): source is a crop of the target canvas."""
    rng = np.random.default_rng(seed)
    canvas = rng.random((30, 30))
    source = canvas[2:26, 3:27].copy()
    return source, canvas


def main():
    source, target = make_demo_data()
    initial = random_nnf(source.shape, target.shape, PATCH_SIZE, seed=0)
    nnf = patchmatch(source, target, patch_size=PATCH_SIZE,
                     iterations=5, seed=0)
    rebuilt = reconstruct(target, nnf, PATCH_SIZE, source.shape)
    print(f"source {source.shape}, target {target.shape}, "
          f"patch {PATCH_SIZE}x{PATCH_SIZE}, nnf {nnf.shape}")
    print(f"mean patch distance, random init: "
          f"{mean_patch_distance(source, target, initial, PATCH_SIZE):.6f}")
    print(f"mean patch distance, PatchMatch:  "
          f"{mean_patch_distance(source, target, nnf, PATCH_SIZE):.6f}")
    print(f"reconstruction MSE: {np.mean((rebuilt - source) ** 2):.8f}")
    return nnf


if __name__ == "__main__":
    main()
