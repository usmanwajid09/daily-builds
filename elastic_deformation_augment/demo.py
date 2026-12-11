"""Demo: elastic deformation wobbles a digit-like stroke pattern."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from elastic_deformation_augment.elastic_deformation_augment import (
    displacement_fields,
    elastic_deform,
)


def make_digit(shape=(64, 64)):
    """A blocky '7'-like stroke pattern."""
    image = np.zeros(shape)
    image[10:16, 14:50] = 1.0       # top bar
    for i in range(38):             # diagonal stroke
        r, c = 16 + i, 46 - i // 2
        image[r:r + 5, c:c + 5] = 1.0
    return image


def main():
    image = make_digit()
    dx, dy = displacement_fields(image.shape, alpha=6.0, sigma=5.0, seed=0)
    warped = elastic_deform(image, alpha=6.0, sigma=5.0, seed=0)
    print(f"max displacement: {max(np.abs(dx).max(), np.abs(dy).max()):.2f} px")
    print(f"ink pixels before {int((image > 0.5).sum())}, "
          f"after {int((warped > 0.5).sum())}")
    print(f"mean abs change: {np.abs(warped - image).mean():.4f}")
    identity = elastic_deform(image, alpha=0.0)
    print(f"alpha=0 identity max error: {np.abs(identity - image).max():.1e}")
    return warped


if __name__ == "__main__":
    main()
