"""Tests for connected_components."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from connected_components.labeling import label_components, component_stats
from connected_components.demo import make_image, CENTRES, MIN_SIZE


def test_three_blobs_above_min_size():
    labels, n = label_components(make_image(), connectivity=8)
    stats = component_stats(labels, n)
    big = [s for s in stats if s["area"] >= MIN_SIZE]
    assert len(big) == 3


def test_centroids_match_planted_centres():
    labels, n = label_components(make_image(), connectivity=8)
    stats = [s for s in component_stats(labels, n) if s["area"] >= MIN_SIZE]
    for s in stats:
        dists = [np.hypot(s["centroid"][0] - cy, s["centroid"][1] - cx)
                 for cy, cx in CENTRES]
        assert min(dists) <= 1.0


def test_noise_dots_are_single_pixel_components():
    labels, n = label_components(make_image(), connectivity=8)
    stats = component_stats(labels, n)
    tiny = [s for s in stats if s["area"] == 1]
    assert len(tiny) == 12


def test_empty_image():
    labels, n = label_components(np.zeros((5, 5), dtype=bool))
    assert n == 0
    assert labels.shape == (5, 5)
    assert component_stats(labels, 0) == []


def test_single_pixel():
    labels, n = label_components(np.array([[0, 0], [0, 1]], dtype=np.uint8))
    assert n == 1
    stats = component_stats(labels, 1)
    assert stats[0]["area"] == 1
    assert stats[0]["centroid"] == (1.0, 1.0)
    assert stats[0]["bbox"] == (1, 1, 2, 2)


def test_diagonal_connectivity():
    img = np.eye(3, dtype=bool)
    _, n8 = label_components(img, connectivity=8)
    _, n4 = label_components(img, connectivity=4)
    assert n8 == 1
    assert n4 == 3


def test_labels_contiguous_and_background_zero():
    labels, n = label_components(make_image(), connectivity=8)
    assert set(np.unique(labels)) == set(range(n + 1))


def test_int_01_input_accepted():
    img = np.zeros((4, 4), dtype=np.uint8)
    img[0:2, 0:2] = 1
    labels, n = label_components(img)
    assert n == 1


def test_validation_errors():
    with pytest.raises(ValueError):
        label_components(np.zeros((3, 3, 3)))
    with pytest.raises(ValueError):
        label_components(np.zeros((0, 3)))
    with pytest.raises(ValueError):
        label_components(np.array([[0, 2], [1, 0]]))
    with pytest.raises(ValueError):
        label_components(np.ones((3, 3), dtype=bool), connectivity=6)
    with pytest.raises(ValueError):
        component_stats(np.zeros((3, 3), dtype=int), -1)
