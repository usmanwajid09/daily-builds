"""Tests for kirsch_edge_detector."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kirsch_edge_detector.edges import (KIRSCH_KERNELS, kirsch_edges,
                                        convolve_3x3)
from kirsch_edge_detector.demo import make_scene


def test_kernels_sum_to_zero():
    assert np.allclose(KIRSCH_KERNELS.sum(axis=(1, 2)), 0.0)


def test_kernels_are_rotations():
    # Each kernel is a 90-degree rotation of another one in the set.
    rotated = np.rot90(KIRSCH_KERNELS[0])
    assert any(np.array_equal(rotated, k) for k in KIRSCH_KERNELS)


def test_uniform_image_zero_response():
    for value in (0, 128, 255):
        mag, _ = kirsch_edges(np.full((20, 20), value, dtype=np.uint8))
        assert np.max(mag) == 0.0


def test_step_edge_detected():
    img = np.zeros((15, 15), dtype=np.uint8)
    img[:, 8:] = 255
    mag, direction = kirsch_edges(img)
    assert mag[:, 7].max() > 1000  # strong response at the step
    assert mag[7, 0] == 0.0       # flat region: no response


def test_step_edge_direction_is_east_or_west():
    img = np.zeros((15, 15), dtype=np.uint8)
    img[:, 8:] = 255
    _, direction = kirsch_edges(img)
    # The strongest kernel at a vertical step is E (2) or W (6).
    assert direction[7, 7] in (2, 6)


def test_disc_and_rectangle_edges_trace_shapes():
    img = make_scene()
    mag, _ = kirsch_edges(img)
    edge_mask = mag > 0.25 * mag.max()
    yy, xx = np.mgrid[0:60, 0:60]
    r = np.sqrt((yy - 20) ** 2 + (xx - 20) ** 2)
    ring = (r >= 9) & (r <= 11)
    assert (edge_mask & ring).sum() >= 0.6 * ring.sum()
    # Rectangle top edge (row 35) and left edge (col 35) detected.
    assert edge_mask[34:36, 40:50].any()
    assert edge_mask[40:48, 34:36].any()
    # Interior of the shapes is flat: no edges.
    assert not edge_mask[20, 20]
    assert not edge_mask[43, 45]


def test_magnitude_and_direction_shapes():
    mag, direction = kirsch_edges(make_scene())
    assert mag.shape == (60, 60) and direction.shape == (60, 60)
    assert direction.min() >= 0 and direction.max() <= 7
    assert np.all(mag >= 0)


def test_convolve_identity_kernel():
    img = np.arange(25, dtype=np.uint8).reshape(5, 5)
    kernel = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=float)
    assert np.array_equal(convolve_3x3(img, kernel), img.astype(float))


def test_validation_errors():
    with pytest.raises(ValueError):
        kirsch_edges(np.zeros((2, 2), dtype=np.uint8))
    with pytest.raises(ValueError):
        kirsch_edges(np.zeros((5, 5, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        kirsch_edges(np.zeros((0, 5), dtype=np.uint8))
    with pytest.raises(ValueError):
        convolve_3x3(np.ones((5, 5)), np.ones((2, 2)))
