"""Demo: recover a bar phantom's angle from its sinogram.

Runnable from any directory:
    python radon_transform/demo.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from radon_transform import estimate_bar_angle, make_bar_phantom, radon_transform


def main():
    true_angle = 35.0
    phantom = make_bar_phantom(size=128, angle_deg=true_angle, length=90, thickness=8)
    angles = np.arange(180, dtype=np.float64)
    sinogram = radon_transform(phantom, angles)
    recovered = estimate_bar_angle(phantom, angles)
    print(f"Phantom shape: {phantom.shape}, true bar angle: {true_angle:.0f} degrees")
    print(f"Sinogram shape: {sinogram.shape} (angles x detector bins)")
    print(f"Recovered angle: {recovered:.0f} degrees (error {abs(recovered - true_angle):.0f} degrees)")


if __name__ == "__main__":
    main()
