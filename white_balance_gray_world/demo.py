"""Demo: remove a warm colour cast with gray-world white balance."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from white_balance_gray_world.white_balance_gray_world import (
    channel_means,
    colour_cast,
    white_balance,
)


def make_cast_image(seed=0, shape=(64, 64), illuminant=(1.4, 1.0, 0.6)):
    """A neutral-average scene photographed under a warm illuminant."""
    rng = np.random.default_rng(seed)
    scene = rng.uniform(40, 180, size=shape + (3,))
    scene += (128.0 - scene.mean(axis=(0, 1)))  # force gray average
    return scene * np.array(illuminant)


def main():
    image = make_cast_image()
    balanced, gains = white_balance(image, method="gray_world")
    print(f"channel means before: {np.round(channel_means(image), 1)}")
    print(f"gains applied:        {np.round(gains, 3)}")
    print(f"channel means after:  {np.round(channel_means(balanced), 1)}")
    print(f"colour cast {colour_cast(image):.3f} -> "
          f"{colour_cast(balanced):.6f}")
    return colour_cast(balanced)


if __name__ == "__main__":
    main()
