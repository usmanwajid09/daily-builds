"""Demo: photometric stereo on a synthetic Lambertian sphere.

Runs standalone from any directory:
    python photometric_stereo/demo.py
"""

import os
import sys

import numpy as np

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

from photometric_stereo.stereo import (  # noqa: E402
    mean_angular_error,
    photometric_stereo,
    render_normal_map,
    synthetic_sphere_images,
)


def main():
    lights = np.array(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [-1.0, 0.0, 1.0],
            [0.0, -1.0, 1.0],
        ],
        dtype=float,
    )
    size = 64
    images, true_normals, true_albedo = synthetic_sphere_images(
        size=size, light_dirs=lights, albedo_value=0.8
    )

    normals, albedo = photometric_stereo(images, lights)

    # Only pixels on the sphere that are lit by >= 3 lights are
    # recoverable (a pixel needs 3 lit lights to solve for g).
    yy, xx = np.mgrid[0:size, 0:size]
    cx = cy = (size - 1) / 2.0
    radius = size / 2.0 - 1.0
    on_sphere = ((xx - cx) ** 2 + (yy - cy) ** 2) <= radius ** 2
    lit_count = (np.einsum("hwc,nc->nhw", true_normals, lights) > 0).sum(axis=0)
    mask = on_sphere & (lit_count >= 3)

    mae = mean_angular_error(normals, true_normals, mask=mask)
    albedo_err = float(np.mean(np.abs(albedo[mask] - true_albedo[mask])))

    print(f"Images: {images.shape[0]} lights, {size}x{size} pixels")
    print(f"Evaluated pixels: {int(mask.sum())} of {int(on_sphere.sum())} "
          f"on-sphere pixels (lit by >= 3 lights)")
    print(f"Mean angular error: {mae:.4f} degrees")
    print(f"Mean albedo error:  {albedo_err:.6f}")
    print(f"Mean recovered albedo (sphere): {albedo[mask].mean():.4f} "
          f"(true: 0.8)")
    normal_map = render_normal_map(normals)
    print(f"Normal map: shape {normal_map.shape}, dtype {normal_map.dtype}, "
          f"range [{normal_map.min()}, {normal_map.max()}]")


if __name__ == "__main__":
    main()
