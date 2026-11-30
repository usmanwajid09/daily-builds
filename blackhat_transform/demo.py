"""Demo: black-hat transform finds dark cracks on a bright surface.

Builds a 60x80 synthetic image (bright background ~200 with noise,
one thin dark horizontal crack, one small dark spot, and one bright
spot as a control), runs the black-hat transform with a 5x5
structuring element, and prints how many dark-feature pixels are
detected and how much of the crack is recovered.
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from blackhat_transform.model import blackhat_transform, detect_dark_features


def make_test_image(height=60, width=80, seed=0):
    """Return (image, crack mask, spot mask)."""
    rng = np.random.default_rng(seed)
    image = rng.normal(200.0, 2.0, size=(height, width))
    crack = np.zeros((height, width), dtype=bool)
    crack[30, 10:70] = True
    image[crack] = 60.0
    yy, xx = np.mgrid[0:height, 0:width]
    spot = (xx - 15) ** 2 + (yy - 50) ** 2 <= 2 ** 2
    image[spot] = 80.0
    bright = (xx - 60) ** 2 + (yy - 12) ** 2 <= 3 ** 2
    image[bright] = 250.0
    return np.clip(image, 0, 255), crack, spot


def main():
    image, crack, spot = make_test_image()
    response = blackhat_transform(image, kernel_size=5)
    detected = detect_dark_features(image, kernel_size=5)
    crack_found = detected[crack].mean()
    spot_found = detected[spot].mean()
    print(f"image: {image.shape[0]}x{image.shape[1]} grayscale, "
          f"crack = {int(crack.sum())} px, spot = {int(spot.sum())} px")
    print(f"black-hat response: max = {response.max():.1f}, "
          f"mean = {response.mean():.2f}")
    print(f"detected dark-feature pixels: {int(detected.sum())}")
    print(f"crack recovered: {crack_found:.0%}, spot recovered: {spot_found:.0%}")
    print("The closing fills the thin dark crack and the small spot, "
          "so closing minus image highlights exactly those features.")
    return {"response": response, "detected": detected}


if __name__ == "__main__":
    main()
