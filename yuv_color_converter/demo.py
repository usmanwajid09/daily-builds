import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Demo: RGB<->YUV round trip and 4:2:0 chroma subsampling cost.

Builds a 64x64 synthetic colour scene (smooth gradients, a saturated
disc, and a fine red/blue checkerboard patch), then prints:
  * PSNR of the plain RGB -> YUV -> RGB round trip (should be huge:
    the transform pair is exact up to float error),
  * the 4:2:0 plane sizes and samples-per-pixel saving,
  * PSNR after 4:2:0 subsampling + upsampling for the whole scene,
    and separately for the smooth part vs the checkerboard patch --
    chroma detail at the single-pixel scale is exactly what 4:2:0
    throws away, smooth colour survives almost untouched.
"""

import numpy as np

from yuv_color_converter.yuv_color_converter import (
    chroma_subsample_roundtrip,
    psnr,
    rgb_to_yuv,
    subsample_420,
    yuv_to_rgb,
)


def make_colour_scene(size=64):
    """Return a synthetic RGB scene with smooth and fine colour detail."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    image = np.stack([
        60.0 + 2.5 * xx,            # red ramp left -> right
        200.0 - 2.0 * yy,           # green ramp top -> bottom
        90.0 + 1.5 * (xx + yy) / 2,  # gentle blue diagonal
    ], axis=2)
    disc = (yy - 20) ** 2 + (xx - 44) ** 2 <= 11 ** 2
    image[disc] = [230.0, 60.0, 40.0]          # saturated red disc
    patch = np.zeros((size, size), dtype=bool)
    patch[40:56, 8:24] = True
    checker = ((yy + xx) % 2 == 0) & patch
    image[checker] = [240.0, 30.0, 30.0]       # red squares
    image[patch & ~checker] = [30.0, 30.0, 240.0]  # blue squares
    return np.clip(image, 0.0, 255.0)


def main():
    image = make_colour_scene(64)
    yuv = rgb_to_yuv(image)
    round_trip = yuv_to_rgb(yuv)
    print(f"image: {image.shape[0]}x{image.shape[1]} RGB, "
          f"Y range [{yuv[:, :, 0].min():.0f}, {yuv[:, :, 0].max():.0f}], "
          f"U range [{yuv[:, :, 1].min():.0f}, {yuv[:, :, 1].max():.0f}], "
          f"V range [{yuv[:, :, 2].min():.0f}, {yuv[:, :, 2].max():.0f}]")
    print(f"RGB -> YUV -> RGB round trip PSNR: "
          f"{psnr(image, round_trip):.1f} dB (exact up to float error)")

    y_plane, u_plane, v_plane = subsample_420(yuv)
    total = y_plane.size + u_plane.size + v_plane.size
    print(f"4:2:0 planes: Y {y_plane.shape}, U {u_plane.shape}, "
          f"V {v_plane.shape} -> {total} samples for "
          f"{image.shape[0] * image.shape[1]} pixels "
          f"({total / (image.shape[0] * image.shape[1]):.1f}/pixel "
          f"vs 3.0 for RGB)")

    subsampled = chroma_subsample_roundtrip(image)
    print(f"after 4:2:0 subsample + upsample: PSNR "
          f"{psnr(image, subsampled):.2f} dB overall")
    print(f"  smooth region (rows 0:36): PSNR "
          f"{psnr(image[:36], subsampled[:36]):.2f} dB")
    print(f"  red/blue checkerboard patch: PSNR "
          f"{psnr(image[40:56, 8:24], subsampled[40:56, 8:24]):.2f} dB "
          f"(single-pixel chroma detail is what 4:2:0 discards)")
    return subsampled


if __name__ == "__main__":
    main()
