"""Demo: thermal_filter iron/rainbow palettes and gamma response."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from thermal_filter.thermal_filter import (
    apply_thermal,
    make_test_image,
    mean_temperature,
    palette_lut,
)


def main():
    image = make_test_image(64, 64)
    print(f"image: 64x64x3 gradients+dark disc, "
          f"mean temperature={mean_temperature(image):.4f}")
    for name in ("iron", "rainbow"):
        lut = palette_lut(name, size=256)
        stops = [np.round(lut[int(t * 255)], 2)
                 for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
        out = apply_thermal(image, palette=name)
        print(f"palette={name:7s} ramp={stops} out mean={out.mean():.4f}")
    for gamma in (0.5, 1.0, 2.0):
        out = apply_thermal(image, gamma=gamma)
        print(f"gamma={gamma:.1f}  mean temperature="
              f"{mean_temperature(image, gamma=gamma):.4f}  "
              f"out mean={out.mean():.4f}")
    ramp = np.tile(np.linspace(0.0, 1.0, 9), (4, 1))
    print(f"gray ramp (iron): "
          f"{np.round(apply_thermal(ramp)[0], 2).tolist()}")


if __name__ == "__main__":
    main()
