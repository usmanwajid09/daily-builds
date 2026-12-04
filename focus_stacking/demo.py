"""Demo: focus stacking on a synthetic image.

Builds a 60x80 sharp scene — a bright disc on the left, a bright
rectangle on the right, plus fine checkerboard texture — then creates
three images from it: one with the left half sharp / right half blurred,
one the opposite way round, and one fully blurred. Focus stacking picks
the sharp pixel at each location, so the composite should be much
closer to the true sharp scene than any single blurred input.
"""

import os
import sys

import numpy as np

# Allow running as `python focus_stacking/demo.py` from the repo root: the
# script's own directory lands on sys.path, not the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from focus_stacking.stacking import focus_stack


def gaussian_kernel_1d(sigma, radius=None):
    """Return a normalised 1D Gaussian kernel (radius defaults to 3 sigma)."""
    if radius is None:
        radius = int(np.ceil(3 * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(x ** 2) / (2 * sigma ** 2))
    return kernel / kernel.sum()


def gaussian_blur(image, sigma=1.5):
    """Blur a 2D image with a separable Gaussian kernel (replicate padding)."""
    kernel = gaussian_kernel_1d(sigma)
    radius = len(kernel) // 2
    padded = np.pad(image, ((0, 0), (radius, radius)), mode="edge")
    tmp = np.zeros_like(image, dtype=np.float64)
    for i, weight in enumerate(kernel):
        tmp += weight * padded[:, i:i + image.shape[1]]
    padded = np.pad(tmp, ((radius, radius), (0, 0)), mode="edge")
    out = np.zeros_like(image, dtype=np.float64)
    for j, weight in enumerate(kernel):
        out += weight * padded[j:j + image.shape[0], :]
    return out


def make_sharp_scene(height=60, width=80):
    """Return a synthetic sharp scene: disc + rectangle + fine texture."""
    image = np.zeros((height, width), dtype=np.float64)
    rows, cols = np.mgrid[0:height, 0:width]
    # Bright disc centred at (30, 25), radius 12.
    image[(rows - 30) ** 2 + (cols - 25) ** 2 <= 12 ** 2] = 255.0
    # Bright rectangle, rows 10-24, cols 50-70.
    image[10:25, 50:71] = 200.0
    # Fine checkerboard texture everywhere, so every region carries
    # high-frequency detail that blur destroys.
    image += 20.0 * ((rows + cols) % 2 == 0)
    return np.clip(image, 0.0, 255.0)


def render_index_map(index_map, row_step=2, col_step=2):
    """Render the focus index map as ASCII art ('0'/'1'/'2' = source image).

    Each character covers a ``row_step`` x ``col_step`` block and shows
    the most common index in the block.
    """
    lines = []
    for r0 in range(0, index_map.shape[0], row_step):
        line = []
        for c0 in range(0, index_map.shape[1], col_step):
            block = index_map[r0:r0 + row_step, c0:c0 + col_step].ravel()
            counts = np.bincount(block, minlength=3)
            line.append(str(int(np.argmax(counts))))
        lines.append("".join(line))
    return "\n".join(lines)


def main():
    sharp = make_sharp_scene()
    blurred = gaussian_blur(sharp, sigma=1.5)
    height, width = sharp.shape
    half = width // 2

    # Image 0: left sharp, right blurred. Image 1: the opposite.
    # Image 2: fully blurred (nothing in focus anywhere).
    img0 = sharp.copy()
    img0[:, half:] = blurred[:, half:]
    img1 = sharp.copy()
    img1[:, :half] = blurred[:, :half]
    img2 = blurred

    stacked, index_map = focus_stack([img0, img1, img2])

    total = index_map.size
    print(f"scene: {height}x{width} grayscale, stack of 3 images")
    for i in range(3):
        count = int((index_map == i).sum())
        print(f"focus index {i}: {count} pixels ({100.0 * count / total:.1f}%)")
    mae_stacked = float(np.mean(np.abs(stacked - sharp)))
    mae_blurred = float(np.mean(np.abs(blurred - sharp)))
    print(f"MAE stacked vs sharp scene: {mae_stacked:.3f}")
    print(f"MAE single blurred image vs sharp scene: {mae_blurred:.3f}")
    print(f"stacked is {mae_blurred / mae_stacked:.1f}x closer to the sharp scene")
    print("focus index map (0 = left sharp, 1 = right sharp, 2 = fully blurred):")
    print(render_index_map(index_map))
    return stacked, index_map


if __name__ == "__main__":
    main()
