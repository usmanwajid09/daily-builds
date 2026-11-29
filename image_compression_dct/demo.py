"""Demo: JPEG-style DCT compression on a synthetic image.

Builds a 64x64 image (smooth gradient + sharp square + stripes),
compresses it at qualities 90, 50 and 10, and reports PSNR and the
estimated compression ratio at each quality.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from image_compression_dct.compression import compress, psnr


def make_image():
    """64x64 image: diagonal gradient + white square + vertical stripes."""
    rows, cols = 64, 64
    rr, cc = np.ogrid[:rows, :cols]
    img = 60.0 + 1.5 * rr + 1.0 * cc  # smooth gradient
    img[20:40, 20:40] = 230.0  # sharp white square
    img[:, 48:64:2] = 200.0  # vertical stripes
    return np.clip(img, 0, 255)


def main():
    img = make_image()
    for quality in (90, 50, 10):
        recon, info = compress(img, quality=quality)
        print(
            f"quality {quality:3d}: PSNR={info['psnr_db']:6.2f} dB, "
            f"ratio={info['compression_ratio']:5.2f}x, "
            f"non-zero coeffs={info['nonzero_coefficients']}"
            f"/{info['total_coefficients']}, "
            f"est. bytes={info['estimated_bytes']} (raw {img.size})"
        )
    recon50, _ = compress(img, quality=50)
    print(f"reconstructed shape: {recon50.shape}, range "
          f"{recon50.min():.1f}..{recon50.max():.1f}")
    print(f"PSNR of image vs itself: {psnr(img, img)}")
    print(f"max abs error at quality 50: "
          f"{np.max(np.abs(img - recon50)):.1f} grey levels")


if __name__ == "__main__":
    main()
