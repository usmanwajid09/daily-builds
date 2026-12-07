"""Tests for radon_transform (rotate-and-sum projections / sinogram)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from radon_transform import (
    estimate_bar_angle,
    make_bar_phantom,
    radon_transform,
    rotate_image,
)


def test_rotate_zero_degrees_is_identity():
    img = np.arange(100, dtype=np.float64).reshape(10, 10)
    assert np.allclose(rotate_image(img, 0), img)


def test_rotate_360_degrees_is_identity():
    img = make_bar_phantom(64, 20, length=40)
    assert np.allclose(rotate_image(img, 360), img, atol=1e-9)


def test_rotate_preserves_shape_and_mass_roughly():
    img = make_bar_phantom(128, 0)
    rotated = rotate_image(img, 30)
    assert rotated.shape == img.shape
    assert rotated.sum() == pytest.approx(img.sum(), rel=0.05)


def test_sinogram_shape():
    img = make_bar_phantom(64, 10, length=40)
    sino = radon_transform(img, [0, 30, 60, 90])
    assert sino.shape == (4, 64)


def test_projection_of_horizontal_bar_at_zero():
    img = make_bar_phantom(128, 0, length=90, thickness=8)
    profile = radon_transform(img, [0])[0]
    assert profile.max() == pytest.approx(90, abs=1)
    assert profile.min() == pytest.approx(0, abs=1e-9)


def test_projection_total_equals_image_mass():
    img = make_bar_phantom(128, 0)
    for angle in (0, 45, 90):
        assert radon_transform(img, [angle])[0].sum() == pytest.approx(
            img.sum(), rel=0.05
        )


def test_estimate_bar_angle_recovers_known_angles():
    for true_angle in (0, 35, 80, 120, 170):
        phantom = make_bar_phantom(128, true_angle)
        assert estimate_bar_angle(phantom) == pytest.approx(true_angle, abs=2)


def test_variance_peaks_at_true_angle():
    phantom = make_bar_phantom(128, 50)
    sino = radon_transform(phantom, np.arange(180))
    assert sino[50].var() > sino[0].var()
    assert sino[50].var() > sino[140].var()


def test_phantom_is_centred_and_binary_at_zero_angle():
    img = make_bar_phantom(128, 0, length=90, thickness=8)
    assert set(np.unique(img)) == {0.0, 1.0}
    assert img.sum() == 90 * 8


@pytest.mark.parametrize(
    "call",
    [
        lambda: rotate_image(np.zeros((4, 4, 3)), 10),
        lambda: rotate_image(np.zeros((0, 4)), 10),
        lambda: rotate_image(np.full((4, 4), np.nan), 10),
        lambda: rotate_image(np.zeros((4, 4)), np.inf),
        lambda: radon_transform(np.zeros((8, 8)), []),
        lambda: radon_transform(np.zeros((8, 8)), [0, np.nan]),
        lambda: make_bar_phantom(4, 0),
        lambda: make_bar_phantom(64, 0, length=100),
        lambda: make_bar_phantom(64, 0, thickness=0),
    ],
)
def test_validation_errors(call):
    with pytest.raises(ValueError):
        call()
