"""Tests for traffic_light_detector."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from traffic_light_detector.model import TrafficLightDetector
from traffic_light_detector.demo import make_scene


@pytest.fixture(scope="module")
def detector():
    return TrafficLightDetector()


def test_red_scene_detected(detector):
    detections = detector.detect(make_scene("red"))
    assert len(detections) == 1
    assert detections[0]["state"] == "red"
    assert detections[0]["confidence"] > 0.5


def test_yellow_scene_detected(detector):
    detections = detector.detect(make_scene("yellow"))
    assert len(detections) == 1
    assert detections[0]["state"] == "yellow"


def test_green_scene_detected(detector):
    detections = detector.detect(make_scene("green"))
    assert len(detections) == 1
    assert detections[0]["state"] == "green"


def test_detect_state_matches(detector):
    assert detector.detect_state(make_scene("red")) == "red"
    assert detector.detect_state(make_scene("green")) == "green"


def test_empty_scene_has_no_detections(detector):
    empty = np.zeros((200, 120, 3), dtype=np.uint8)
    empty[:, :] = (15, 15, 20)
    assert detector.detect(empty) == []
    assert detector.detect_state(empty) is None


def test_bbox_inside_image(detector):
    for state in ("red", "yellow", "green"):
        det = detector.detect(make_scene(state))[0]
        x, y, w, h = det["bbox"]
        assert 0 <= x and 0 <= y and x + w <= 120 and y + h <= 200
        assert w > 0 and h > 0


def test_bbox_roughly_matches_circle(detector):
    det = detector.detect(make_scene("red"))[0]
    x, y, w, h = det["bbox"]
    # Circle radius 15 -> bbox about 31x31.
    assert 25 <= w <= 35 and 25 <= h <= 35


def test_two_lights_detected(detector):
    scene = make_scene("red")
    yy, xx = np.mgrid[0:200, 0:120]
    mask = (yy - 160) ** 2 + (xx - 60) ** 2 <= 15 ** 2
    scene[mask] = (30, 230, 60)
    states = {d["state"] for d in detector.detect(scene)}
    assert states == {"red", "green"}


def test_tiny_speck_ignored(detector):
    scene = np.zeros((100, 100, 3), dtype=np.uint8)
    scene[10:12, 10:12] = (255, 30, 30)  # 4 red pixels only
    assert detector.detect(scene) == []


def test_invalid_input_raises(detector):
    with pytest.raises(ValueError):
        detector.detect(np.zeros((100, 100), dtype=np.uint8))
    with pytest.raises(ValueError):
        detector.detect(np.zeros((100, 100, 4), dtype=np.uint8))
    with pytest.raises(ValueError):
        detector.detect(np.zeros((0, 0, 3), dtype=np.uint8))


def test_confidence_in_range(detector):
    for state in ("red", "yellow", "green"):
        for det in detector.detect(make_scene(state)):
            assert 0.0 <= det["confidence"] <= 1.0
            assert det["area"] >= 20


def test_bad_min_area_raises():
    with pytest.raises(ValueError):
        TrafficLightDetector(min_area=0)


def test_non_circular_blob_low_confidence(detector):
    # A long red bar: rectangular, not circular -> low circularity.
    scene = np.zeros((100, 100, 3), dtype=np.uint8)
    scene[40:50, 10:90] = (255, 30, 30)
    detections = detector.detect(scene)
    if detections:
        assert detections[0]["confidence"] < 0.9
