"""Tests for image_morphing."""

import numpy as np
import pytest

from image_morphing.model import (
    bilinear_sample,
    fan_triangulation,
    morph_images,
    morph_sequence,
    warp_image,
)
from image_morphing.demo import (
    make_diamond,
    make_control_points,
    make_square,
)


def _points():
    return make_control_points()


def test_morph_endpoints_reproduce_sources():
    square = make_square()
    diamond = make_diamond()
    ps, pd = _points()
    start = morph_images(square, diamond, ps, pd, 0.0)
    end = morph_images(square, diamond, ps, pd, 1.0)
    assert np.mean((start - square) ** 2) < 1e-6
    assert np.mean((end - diamond) ** 2) < 1e-6


def test_mid_morph_area_between_sources():
    square = make_square()
    diamond = make_diamond()
    ps, pd = _points()
    mid = morph_images(square, diamond, ps, pd, 0.5)
    area_sq = int((square > 127).sum())
    area_di = int((diamond > 127).sum())
    area_mid = int((mid > 127).sum())
    assert area_di < area_mid < area_sq


def test_mid_morph_is_a_blend_not_a_copy():
    square = make_square()
    diamond = make_diamond()
    ps, pd = _points()
    mid = morph_images(square, diamond, ps, pd, 0.5)
    assert np.mean((mid - square) ** 2) > 100.0
    assert np.mean((mid - diamond) ** 2) > 100.0


def test_morph_sequence_endpoints_and_length():
    square = make_square()
    diamond = make_diamond()
    ps, pd = _points()
    frames = morph_sequence(square, diamond, ps, pd, n_frames=5)
    assert len(frames) == 5
    assert np.mean((frames[0] - square) ** 2) < 1e-6
    assert np.mean((frames[-1] - diamond) ** 2) < 1e-6
    # Areas shrink monotonically from square to diamond.
    areas = [int((f > 127).sum()) for f in frames]
    assert all(a >= b for a, b in zip(areas, areas[1:]))


def test_warp_identity():
    image = make_diamond()
    ps, _ = _points()
    warped = warp_image(image, ps, ps)
    assert np.mean((warped - image) ** 2) < 1e-6


def test_warp_moves_shape_with_points():
    # Warping the square's geometry onto the diamond's points should
    # shrink it to (about) the diamond's area of 685 px.
    square = make_square()
    ps, pd = _points()
    warped = warp_image(square, ps, pd)
    area = int((warped > 127).sum())
    assert 600 < area < 750


def test_fan_triangulation_covers_ring():
    tris = fan_triangulation(8)
    assert tris.shape == (8, 3)
    assert set(tris[:, 0]) == {0}
    assert sorted(set(tris[:, 1].tolist()) | set(tris[:, 2].tolist())) \
        == list(range(1, 9))


def test_bilinear_sample_known_values():
    image = np.array([[0.0, 100.0], [200.0, 255.0]])
    assert bilinear_sample(image, 0.0, 0.0) == pytest.approx(0.0)
    assert bilinear_sample(image, 1.0, 1.0) == pytest.approx(255.0)
    assert bilinear_sample(image, 0.5, 0.5) == pytest.approx(138.75)
    assert bilinear_sample(image, 0.5, 0.0) == pytest.approx(50.0)


def test_invalid_t_raises():
    square = make_square()
    diamond = make_diamond()
    ps, pd = _points()
    with pytest.raises(ValueError, match="t must be in"):
        morph_images(square, diamond, ps, pd, 1.5)
    with pytest.raises(ValueError, match="t must be in"):
        morph_images(square, diamond, ps, pd, -0.1)


def test_mismatched_shapes_raise():
    ps, pd = _points()
    with pytest.raises(ValueError, match="shapes differ"):
        morph_images(np.zeros((8, 8)), np.zeros((9, 9)), ps, pd, 0.5)
    with pytest.raises(ValueError, match="does not match"):
        morph_images(np.zeros((8, 8)), np.zeros((8, 8)),
                     ps, pd[:8], 0.5)


def test_morph_sequence_too_few_frames_raises():
    square = make_square()
    diamond = make_diamond()
    ps, pd = _points()
    with pytest.raises(ValueError, match="n_frames"):
        morph_sequence(square, diamond, ps, pd, n_frames=1)


def test_non_2d_image_raises():
    ps, pd = _points()
    with pytest.raises(ValueError, match="2-D"):
        morph_images(np.zeros((4, 4, 3)), np.zeros((4, 4)), ps, pd, 0.5)
