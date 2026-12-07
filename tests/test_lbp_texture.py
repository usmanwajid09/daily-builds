"""Tests for lbp_texture (uniform-pattern LBP histograms)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from lbp_texture import (
    chi_square_distance,
    classify_texture,
    lbp_codes,
    lbp_histogram,
    make_texture,
)

KINDS = ["stripes_h", "stripes_v", "checker", "dots", "noise"]


def test_codes_shape_and_range():
    codes = lbp_codes(make_texture("checker", 64, seed=0))
    assert codes.shape == (62, 62)
    assert codes.min() >= 0 and codes.max() <= 255


def test_flat_image_all_neighbours_ge_centre():
    codes = lbp_codes(np.full((10, 10), 100.0))
    assert (codes == 255).all()


def test_bright_centre_gives_zero_code():
    img = np.zeros((5, 5))
    img[2, 2] = 255
    assert lbp_codes(img)[1, 1] == 0


def test_histogram_59_bins_normalised():
    hist = lbp_histogram(make_texture("dots", 64, seed=0))
    assert hist.shape == (59,)
    assert hist.sum() == pytest.approx(1.0)
    assert (hist >= 0).all()


def test_histogram_unnormalised_counts_pixels():
    hist = lbp_histogram(make_texture("dots", 64, seed=0), normalize=False)
    assert hist.sum() == 62 * 62


def test_chi_square_self_distance_zero_and_symmetric():
    a = lbp_histogram(make_texture("stripes_h", 64, seed=0))
    b = lbp_histogram(make_texture("checker", 64, seed=0))
    assert chi_square_distance(a, a) == 0.0
    assert chi_square_distance(a, b) == pytest.approx(chi_square_distance(b, a))
    assert chi_square_distance(a, b) > 0


def test_same_texture_closer_than_different():
    ref = lbp_histogram(make_texture("stripes_h", 64, seed=1))
    same = lbp_histogram(make_texture("stripes_h", 64, seed=2))
    diff = lbp_histogram(make_texture("noise", 64, seed=2))
    assert chi_square_distance(ref, same) < chi_square_distance(ref, diff)


def test_classification_accuracy_on_synthetic_textures():
    references = [make_texture(kind, 64, seed=1) for kind in KINDS]
    correct = sum(
        classify_texture(make_texture(kind, 64, seed=seed), references, KINDS) == kind
        for kind in KINDS for seed in (2, 3, 4)
    )
    assert correct == 15


def test_texture_deterministic_with_seed():
    assert np.array_equal(make_texture("dots", 32, seed=7),
                          make_texture("dots", 32, seed=7))


@pytest.mark.parametrize(
    "call",
    [
        lambda: lbp_codes(np.zeros((2, 10))),
        lambda: lbp_codes(np.zeros((10, 10, 3))),
        lambda: lbp_codes(np.full((10, 10), np.inf)),
        lambda: chi_square_distance(np.ones(3), np.ones(4)),
        lambda: chi_square_distance(np.array([1.0, -1.0]), np.ones(2)),
        lambda: classify_texture(make_texture("dots", 32), [], []),
        lambda: classify_texture(make_texture("dots", 32),
                                 [make_texture("dots", 32)], ["a", "b"]),
        lambda: make_texture("plaid"),
        lambda: make_texture("dots", size=4),
    ],
)
def test_validation_errors(call):
    with pytest.raises(ValueError):
        call()
