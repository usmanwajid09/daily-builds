"""Demo: traffic-light detection on synthetic scenes (red/green/yellow)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from traffic_light_detector.model import TrafficLightDetector

HEIGHT, WIDTH = 200, 120
CENTERS = {"red": (40, 60), "yellow": (100, 60), "green": (160, 60)}
LIT = {"red": (255, 30, 30), "yellow": (255, 220, 30), "green": (30, 230, 60)}
DIM = {"red": (70, 20, 20), "yellow": (70, 60, 20), "green": (20, 70, 20)}
RADIUS = 15


def make_scene(lit_state):
    """Dark scene with a vertical traffic light; only `lit_state` is bright."""
    scene = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    scene[:, :] = (15, 15, 20)  # night background
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    scene[20:185, 52:68] = (40, 40, 45)  # pole + housing
    for state, (cy, cx) in CENTERS.items():
        colour = LIT[state] if state == lit_state else DIM[state]
        mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= RADIUS ** 2
        scene[mask] = colour
    return scene


def main():
    detector = TrafficLightDetector()
    for state in ("red", "yellow", "green"):
        scene = make_scene(state)
        detections = detector.detect(scene)
        print("Scene with %s lit: %d detection(s)" % (state, len(detections)))
        for det in detections:
            print("  state=%s bbox=%s area=%d confidence=%.4f"
                  % (det["state"], det["bbox"], det["area"], det["confidence"]))
        assert detections and detections[0]["state"] == state
        print("  -> detected state: %s (expected %s) OK" % (detections[0]["state"], state))
        print()
    empty = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    empty[:, :] = (15, 15, 20)
    print("Empty night scene: %d detection(s) (expected 0)"
          % len(detector.detect(empty)))


if __name__ == "__main__":
    main()
