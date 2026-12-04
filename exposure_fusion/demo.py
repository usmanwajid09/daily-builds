"""Demo: Mertens exposure fusion on a synthetic bracketed scene.

Builds a 64x96 RGB scene — a bright sky gradient over a dark
foreground shape with mid-tone texture — and three exposures of it
(0.35x, 1.0x, 2.2x). Fuses them with :func:`exposure_fusion.exposure_fusion`
and prints numeric proof the fusion kept detail in both extremes:
the fused bright region is darker than the overexposed shot's, and
the fused dark region is brighter than the underexposed shot's.
"""

import os
import sys

import numpy as np

# Allow running as `python exposure_fusion/demo.py` from the repo root:
# the script's own directory lands on sys.path, not the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exposure_fusion import combined_weights, exposure_fusion


def make_scene(height=64, width=96):
    """Synthetic RGB scene in [0, 1]: bright sky, dark foreground, texture."""
    rows, cols = np.mgrid[0:height, 0:width].astype(np.float64)
    scene = np.zeros((height, width, 3), dtype=np.float64)

    # Bright sky: vertical gradient, 0.95 at the top fading to 0.55.
    sky = 0.95 - 0.40 * (rows / height)
    # Mid-tone ground with a checker texture for contrast.
    ground = 0.45 + 0.10 * ((rows // 4 + cols // 4) % 2)
    # Dark foreground shape: a circle in the lower half.
    circle = (rows - 46) ** 2 + (cols - 48) ** 2 <= 16 ** 2

    base = np.where(rows < height // 2, sky, ground)
    base = np.where(circle, 0.08, base)
    # Give the sky a warm tint and the ground a cool one.
    scene[:, :, 0] = np.clip(base * 1.05, 0, 1)
    scene[:, :, 1] = base
    scene[:, :, 2] = np.clip(base * 0.85, 0, 1)
    return scene


def make_exposures(scene, factors=(0.35, 1.0, 2.2)):
    """Return the scene at each exposure factor, clipped to [0, 1]."""
    return [np.clip(scene * f, 0.0, 1.0) for f in factors]


def main():
    scene = make_scene()
    exposures = make_exposures(scene)
    fused = exposure_fusion(exposures, levels=4)
    weights = combined_weights(exposures)

    grey = fused.mean(axis=2)
    bright = grey[:16, :]            # sky rows
    dark = grey[40:56, 40:56]        # inside the dark circle
    under_dark = exposures[0].mean(axis=2)[40:56, 40:56]
    over_bright = exposures[2].mean(axis=2)[:16, :]

    print(f"scene: {scene.shape[1]}x{scene.shape[0]} RGB, "
          f"3 exposures (0.35x, 1.0x, 2.2x)")
    print(f"fused: mean={grey.mean():.4f} std={grey.std():.4f} "
          f"min={grey.min():.4f} max={grey.max():.4f}")
    print(f"bright region (sky): fused mean={bright.mean():.4f} "
          f"vs overexposed mean={over_bright.mean():.4f}")
    print(f"dark region (circle): fused mean={dark.mean():.4f} "
          f"vs underexposed mean={under_dark.mean():.4f}")
    for i, w in enumerate(weights):
        print(f"mean weight, exposure {i} (factor "
              f"{(0.35, 1.0, 2.2)[i]}x): {w.mean():.4f}")
    return fused


if __name__ == "__main__":
    main()
