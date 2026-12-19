"""Demo: vignette_filter centre vs corner brightness."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vignette_filter.vignette_filter import (
    apply_vignette,
    make_test_image,
    vignette_mask,
)


def main():
    image = make_test_image(65, 65)  # odd size: exact centre pixel
    print(f"image: 65x65x3 gradients+disc, mean={image.mean():.4f}")
    for strength, falloff in ((0.0, 2.0), (0.6, 1.0), (0.6, 2.0), (1.0, 2.0)):
        out = apply_vignette(image, strength=strength, falloff=falloff)
        mask = vignette_mask(65, 65, strength=strength, falloff=falloff)
        print(f"strength={strength:.1f} falloff={falloff:.1f}  "
              f"mean {image.mean():.4f} -> {out.mean():.4f}  "
              f"mask centre={mask[32, 32]:.3f} corner={mask[0, 0]:.3f} "
              f"edge-mid={mask[0, 32]:.3f}")


if __name__ == "__main__":
    main()
