"""Demo: tone-map a synthetic HDR scene (dark room, bright window)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from hdr_tone_mapping.hdr_tone_mapping import (
    log_average_luminance,
    tone_map,
)


def main():
    scene = np.full((60, 90, 3), 0.05)          # dim room
    scene[10:35, 55:85] = [180.0, 160.0, 120.0]  # sunlit window
    scene[40:55, 10:30] = [0.4, 0.1, 0.1]        # red sofa in shadow
    scene[5, 5] = [2000.0, 2000.0, 2000.0]       # specular glint
    print(f"HDR scene {scene.shape}: max {scene.max():.0f}, "
          f"log-average luminance {log_average_luminance(scene):.3f}")

    probes = {"room wall": (30, 20), "red sofa": (47, 20),
              "window": (20, 70), "glint": (5, 5)}
    for method in ("reinhard", "exponential", "local"):
        out = tone_map(scene, method=method, exposure=2.0, gamma=2.2)
        readings = ", ".join(
            f"{name} {out[row, col].mean():.3f}"
            for name, (row, col) in probes.items())
        print(f"{method:12s} range [{out.min():.3f}, {out.max():.3f}]  "
              f"{readings}")
    white = tone_map(scene, method="reinhard", exposure=1.0,
                     white_point=180.0)
    print(f"reinhard white_point=180: window maps to "
          f"{white[20, 70].mean():.3f} (mean of channels)")


if __name__ == "__main__":
    main()
