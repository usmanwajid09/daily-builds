"""Tests for grabcut_segmentation."""

import numpy as np
import pytest

from grabcut_segmentation.model import (
    fit_gmm,
    gmm_negative_log_likelihood,
    iou_score,
    segment,
)
from grabcut_segmentation.demo import make_test_image


def test_output_shape_and_dtype():
    image, _ = make_test_image()
    mask = segment(image, (18, 8, 62, 52))
    assert mask.shape == image.shape
    assert mask.dtype == bool


def test_disc_recovered_with_high_iou():
    image, disc = make_test_image()
    mask = segment(image, (18, 8, 62, 52))
    assert iou_score(mask, disc) > 0.90


def test_nothing_outside_rect_is_foreground():
    image, _ = make_test_image()
    mask = segment(image, (18, 8, 62, 52))
    outside = np.ones(image.shape, dtype=bool)
    outside[8:52, 18:62] = False
    assert not mask[outside].any()


def test_rect_outside_image_raises():
    image, _ = make_test_image()
    with pytest.raises(ValueError, match="inside the image"):
        segment(image, (0, 0, 200, 200))


def test_rect_with_wrong_length_raises():
    image, _ = make_test_image()
    with pytest.raises(ValueError, match="x0, y0, x1, y1"):
        segment(image, (10, 10, 20))


def test_non_2d_image_raises():
    with pytest.raises(ValueError, match="2-D"):
        segment(np.zeros((5, 5, 3)), (0, 0, 4, 4))


def test_invalid_n_components_raises():
    image, _ = make_test_image()
    with pytest.raises(ValueError, match="n_components"):
        segment(image, (18, 8, 62, 52), n_components=0)


def test_negative_smooth_weight_raises():
    image, _ = make_test_image()
    with pytest.raises(ValueError, match="smooth_weight"):
        segment(image, (18, 8, 62, 52), smooth_weight=-1.0)


def test_gmm_fits_two_clusters():
    rng = np.random.default_rng(0)
    values = np.concatenate([
        rng.normal(50.0, 2.0, size=200),
        rng.normal(150.0, 2.0, size=200),
    ])
    gmm = fit_gmm(values, n_components=2, seed=0)
    means = np.sort(gmm["means"])
    assert abs(means[0] - 50.0) < 2.0
    assert abs(means[1] - 150.0) < 2.0
    assert abs(gmm["weights"].sum() - 1.0) < 1e-9


def test_gmm_nll_prefers_own_cluster():
    gmm = {"weights": np.array([0.5, 0.5]),
           "means": np.array([50.0, 150.0]),
           "variances": np.array([4.0, 4.0])}
    values = np.array([50.0, 150.0, 100.0])
    nll = gmm_negative_log_likelihood(values, gmm)
    assert nll[0] < nll[2]
    assert nll[1] < nll[2]


def test_iou_score_known_values():
    a = np.array([[True, False], [False, True]])
    b = np.array([[True, True], [False, True]])
    assert iou_score(a, b) == pytest.approx(2 / 3)
    assert iou_score(a, a) == 1.0
    assert iou_score(a, ~a) == 0.0


def test_iou_shape_mismatch_raises():
    with pytest.raises(ValueError, match="does not match"):
        iou_score(np.zeros((3, 3), dtype=bool), np.zeros((4, 4), dtype=bool))
