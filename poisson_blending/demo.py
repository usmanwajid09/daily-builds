"""Demo: Poisson blending vs naive paste of a bright disc patch.

Builds a 60x80 target with a smooth gradient background and a 24x24
source patch holding a bright disc, blends the disc-shaped region
into the target with the Poisson solver, and compares the seam error
(mean jump across the patch boundary) against a naive paste.
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from poisson_blending.model import naive_paste, poisson_blend, seam_error


def make_scene(height=60, width=80, patch=24, seed=0):
    """Return (target, source, top_left, disc mask).

    The source patch is a smooth bump (a flat base plus a Gaussian
    hump) so its gradients are gentle: Poisson blending can match the
    target on the boundary while keeping the bump, while a naive
    paste leaves a visible step at the boundary.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    target = 80.0 + 1.2 * xx + 0.3 * yy
    target = target + rng.normal(0.0, 1.0, size=target.shape)
    py, px = np.mgrid[0:patch, 0:patch]
    r2 = (px - patch // 2) ** 2 + (py - patch // 2) ** 2
    source = 170.0 + 45.0 * np.exp(-r2 / (2.0 * 5.0 ** 2))
    disc = r2 <= 11 ** 2
    source = source + rng.normal(0.0, 1.0, size=source.shape)
    top_left = (18, 28)
    return np.clip(target, 0, 255), np.clip(source, 0, 255), top_left, disc


def main():
    target, source, top_left, disc = make_scene()
    blended = poisson_blend(target, source, top_left, mask=disc)
    pasted = naive_paste(target, source, top_left, mask=disc)
    seam_poisson = seam_error(blended, target, top_left, disc)
    seam_naive = seam_error(pasted, target, top_left, disc)
    print(f"target: {target.shape[0]}x{target.shape[1]}, "
          f"patch: {source.shape[0]}x{source.shape[1]} at {top_left}, "
          f"mask = {int(disc.sum())} px")
    print(f"naive paste seam error:   {seam_naive:.2f}")
    print(f"Poisson blend seam error: {seam_poisson:.2f}")
    print(f"seam reduced by "
          f"{100.0 * (1.0 - seam_poisson / seam_naive):.1f}%")
    print("Poisson blending keeps the source gradients while matching "
          "the target on the boundary, so the disc sits seamlessly.")
    return {"blended": blended, "pasted": pasted,
            "seam_poisson": seam_poisson, "seam_naive": seam_naive}


if __name__ == "__main__":
    main()
