"""Tests for fourier_descriptors."""

import numpy as np
import pytest

from fourier_descriptors import (
    contour_to_complex,
    descriptor_distance,
    fourier_descriptors,
    match_shape,
    normalise_descriptors,
    reconstruct_shape,
    resample_contour,
    truncate_descriptors,
)
from fourier_descriptors.demo import (
    make_circle,
    make_ellipse,
    make_square,
    make_triangle,
)


def _mean_error(original, reconstructed):
    return float(np.mean(np.linalg.norm(original - reconstructed, axis=1)))


def test_full_descriptors_reconstruct_exactly():
    for shape in (make_circle(), make_square(), make_triangle()):
        recon = reconstruct_shape(fourier_descriptors(shape))
        assert recon.shape == shape.shape
        assert _mean_error(shape, recon) < 1e-10


def test_truncation_circle_still_accurate_but_square_worse():
    circle = make_circle()
    square = make_square()
    circle_err5 = _mean_error(
        circle,
        reconstruct_shape(truncate_descriptors(fourier_descriptors(circle), 5)),
    )
    square_err5 = _mean_error(
        square,
        reconstruct_shape(truncate_descriptors(fourier_descriptors(square), 5)),
    )
    assert circle_err5 < 0.05  # a circle needs only F1
    assert square_err5 > circle_err5  # corners live in high frequencies


def test_truncation_error_grows_as_n_keep_shrinks():
    square = make_square()
    desc = fourier_descriptors(square)
    err32 = _mean_error(
        square, reconstruct_shape(truncate_descriptors(desc, 32))
    )
    err10 = _mean_error(
        square, reconstruct_shape(truncate_descriptors(desc, 10))
    )
    err5 = _mean_error(
        square, reconstruct_shape(truncate_descriptors(desc, 5))
    )
    assert err5 > err10 > err32


def test_truncate_keeps_dc_and_symmetric_frequencies():
    desc = fourier_descriptors(make_square())
    trunc = truncate_descriptors(desc, 5)
    assert trunc[0] == desc[0]
    assert np.allclose(trunc[1:3], desc[1:3])
    assert np.allclose(trunc[-2:], desc[-2:])
    assert np.all(trunc[3:-2] == 0)
    assert np.allclose(
        truncate_descriptors(desc, len(desc)), desc
    )


def test_normalised_descriptors_translation_invariant():
    circle = make_circle()
    moved = make_circle(centre=(37.0, -21.0))
    d = descriptor_distance(
        fourier_descriptors(circle), fourier_descriptors(moved)
    )
    assert d == pytest.approx(0.0, abs=1e-12)


def test_normalised_descriptors_scale_invariant():
    circle = make_circle()
    scaled = make_circle(radius=42.0)
    d = descriptor_distance(
        fourier_descriptors(circle), fourier_descriptors(scaled)
    )
    assert d == pytest.approx(0.0, abs=1e-12)


def test_normalised_descriptors_rotation_invariant():
    square = make_square()
    angle = np.deg2rad(30.0)
    rot = np.array([
        [np.cos(angle), -np.sin(angle)],
        [np.sin(angle), np.cos(angle)],
    ])
    rotated = square @ rot.T
    d = descriptor_distance(
        fourier_descriptors(square), fourier_descriptors(rotated)
    )
    assert d == pytest.approx(0.0, abs=1e-10)


def test_circle_closer_to_ellipse_than_to_square():
    circle = make_circle()
    d_ellipse = descriptor_distance(
        truncate_descriptors(fourier_descriptors(circle), 10),
        truncate_descriptors(fourier_descriptors(make_ellipse()), 10),
    )
    d_square = descriptor_distance(
        truncate_descriptors(fourier_descriptors(circle), 10),
        truncate_descriptors(fourier_descriptors(make_square()), 10),
    )
    assert d_ellipse < d_square
    assert d_square > 0.1


def test_match_shape_picks_circle_for_noisy_circle():
    rng = np.random.default_rng(0)
    query = make_circle() + rng.normal(0.0, 0.3, (128, 2))
    candidates = [make_circle(), make_ellipse(), make_square(), make_triangle()]
    best, distances = match_shape(query, candidates)
    assert best == 0
    assert len(distances) == 4
    assert distances[0] == distances.min()
    assert distances[0] < distances[1]


def test_match_shape_picks_square_for_square_query():
    best, _ = match_shape(
        make_square(), [make_circle(), make_ellipse(), make_square(), make_triangle()]
    )
    assert best == 2


def test_resample_contour_common_length():
    square = make_square(n=40)
    resampled = resample_contour(square, 128)
    assert resampled.shape == (128, 2)
    # Still a square of half-side 10: corners stay far from the centre.
    radii = np.linalg.norm(resampled, axis=1)
    assert radii.max() == pytest.approx(10 * np.sqrt(2), abs=0.5)
    assert radii.min() == pytest.approx(10.0, abs=0.5)


def test_invalid_contour_shapes_raise():
    with pytest.raises(ValueError):
        contour_to_complex(np.zeros((5, 3)))  # not Nx2
    with pytest.raises(ValueError):
        contour_to_complex(np.zeros(10))  # 1D
    with pytest.raises(ValueError):
        contour_to_complex(np.zeros((3, 2)))  # too few points
    with pytest.raises(ValueError):
        contour_to_complex(np.full((5, 2), np.nan))  # non-finite
    with pytest.raises(ValueError):
        fourier_descriptors([[0, 0], [1, 0]])  # too few points


def test_n_keep_out_of_range_raises():
    desc = fourier_descriptors(make_circle())
    with pytest.raises(ValueError):
        truncate_descriptors(desc, 0)
    with pytest.raises(ValueError):
        truncate_descriptors(desc, len(desc) + 1)
    with pytest.raises(ValueError):
        truncate_descriptors(desc, 2.5)


def test_empty_candidates_raises():
    with pytest.raises(ValueError):
        match_shape(make_circle(), [])
    with pytest.raises(ValueError):
        match_shape(make_circle(), [make_circle()], n_keep=1)


def test_mismatched_descriptor_lengths_raise():
    a = fourier_descriptors(make_circle(n=128))
    b = fourier_descriptors(make_circle(n=64))
    with pytest.raises(ValueError):
        descriptor_distance(a, b)


def test_determinism():
    shape = make_square()
    d1 = fourier_descriptors(shape)
    d2 = fourier_descriptors(shape)
    assert np.array_equal(d1, d2)
    r1 = resample_contour(shape, 64)
    r2 = resample_contour(shape, 64)
    assert np.array_equal(r1, r2)
    best1, dist1 = match_shape(
        make_circle(), [make_circle(), make_square()]
    )
    best2, dist2 = match_shape(
        make_circle(), [make_circle(), make_square()]
    )
    assert best1 == best2
    assert np.array_equal(dist1, dist2)


def test_reconstruct_shape_with_n_points():
    desc = fourier_descriptors(make_circle())
    recon = reconstruct_shape(desc, n_points=64)
    assert recon.shape == (64, 2)
    radii = np.linalg.norm(recon, axis=1)
    assert np.allclose(radii, 10.0, atol=1e-8)
