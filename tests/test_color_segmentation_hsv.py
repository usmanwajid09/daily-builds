"""Tests for color_segmentation_hsv."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from color_segmentation_hsv.segmentation import (rgb_to_hsv, segment_hsv,
                                                 largest_region_bbox)
from color_segmentation_hsv.demo import make_scene


def test_rgb_to_hsv_pure_colours():
    img = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255],
                     [255, 255, 255], [0, 0, 0], [128, 128, 128]]], dtype=np.uint8)
    hsv = rgb_to_hsv(img)[0]
    assert hsv[0, 0] == pytest.approx(0.0) and hsv[0, 1] == pytest.approx(1.0)
    assert hsv[1, 0] == pytest.approx(120.0)
    assert hsv[2, 0] == pytest.approx(240.0)
    assert hsv[3, 1] == pytest.approx(0.0) and hsv[3, 2] == pytest.approx(1.0)
    assert hsv[4, 2] == pytest.approx(0.0)
    assert hsv[5, 1] == pytest.approx(0.0)


def test_rgb_to_hsv_yellow():
    img = np.array([[[255, 255, 0]]], dtype=np.uint8)
    hsv = rgb_to_hsv(img)[0, 0]
    assert hsv[0] == pytest.approx(60.0)
    assert hsv[1] == pytest.approx(1.0)


def test_segment_red_wraparound_hue():
    img = np.zeros((4, 4, 3), dtype=np.uint8)
    img[:, :] = (220, 30, 30)  # red, hue ~0
    mask = segment_hsv(img, 350, 10, sat_min=0.5, val_min=0.3)
    assert mask.all()
    # Same hue range must NOT catch green.
    img[:, :] = (30, 220, 30)
    assert not segment_hsv(img, 350, 10, sat_min=0.5, val_min=0.3).any()


def test_segment_blue_non_wrapping():
    img = np.zeros((4, 4, 3), dtype=np.uint8)
    img[:, :] = (30, 30, 220)
    mask = segment_hsv(img, 200, 260, sat_min=0.5, val_min=0.3)
    assert mask.all()


def test_segment_rejects_grey_background():
    img = np.full((4, 4, 3), 128, dtype=np.uint8)
    assert not segment_hsv(img, 350, 10, sat_min=0.5, val_min=0.3).any()


def test_red_disc_bbox_within_few_px():
    img = make_scene()
    mask = segment_hsv(img, 350, 10, sat_min=0.5, val_min=0.3)
    bbox = largest_region_bbox(mask)
    assert bbox is not None
    x0, y0, x1, y1, area = bbox
    assert abs(x0 - 18) <= 2 and abs(y0 - 18) <= 2
    assert abs(x1 - 43) <= 2 and abs(y1 - 43) <= 2
    assert abs(area - 452) <= 30  # pi * 12^2 = 452


def test_blue_rectangle_not_in_red_mask():
    img = make_scene()
    mask = segment_hsv(img, 350, 10, sat_min=0.5, val_min=0.3)
    assert not mask[60:80, 60:85].any()


def test_largest_region_picks_biggest():
    mask = np.zeros((10, 10), dtype=bool)
    mask[0:2, 0:2] = True    # area 4
    mask[5:9, 5:9] = True    # area 16
    bbox = largest_region_bbox(mask)
    assert bbox == (5, 5, 9, 9, 16)


def test_largest_region_empty_mask():
    assert largest_region_bbox(np.zeros((5, 5), dtype=bool)) is None


def test_validation_errors():
    with pytest.raises(ValueError):
        rgb_to_hsv(np.zeros((5, 5), dtype=np.uint8))
    with pytest.raises(ValueError):
        rgb_to_hsv(np.zeros((5, 5, 4), dtype=np.uint8))
    with pytest.raises(ValueError):
        segment_hsv(np.zeros((5, 5, 3), dtype=np.uint8), -1, 10)
    with pytest.raises(ValueError):
        segment_hsv(np.zeros((5, 5, 3), dtype=np.uint8), 0, 10, sat_min=1.5)
    with pytest.raises(ValueError):
        largest_region_bbox(np.zeros((5, 5, 3), dtype=bool))
