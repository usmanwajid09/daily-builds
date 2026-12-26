import numpy as np
import pytest

from otsu_thresholding import (
    between_class_variance, binarize, class_statistics, histogram, otsu_threshold,
)


def bimodal(seed=1):
    rng = np.random.default_rng(seed)
    img = rng.normal(40, 10, (80, 100))
    yy, xx = np.mgrid[0:80, 0:100]
    discs = ((yy - 25) ** 2 + (xx - 30) ** 2 <= 15 ** 2) | ((yy - 55) ** 2 + (xx - 70) ** 2 <= 12 ** 2)
    img[discs] = rng.normal(200, 12, discs.sum())
    return np.clip(img, 0, 255), discs


def test_threshold_between_modes():
    img, _ = bimodal()
    assert 60 < otsu_threshold(img) < 160


def test_binarize_recovers_discs():
    img, discs = bimodal()
    mask = binarize(img)
    assert (mask == discs).mean() > 0.99


def test_two_value_image_threshold_is_dark_value():
    img = np.where(np.arange(100).reshape(10, 10) < 50, 30.0, 220.0)
    assert otsu_threshold(img) == 30
    assert binarize(img).sum() == 50


def test_constant_image():
    img = np.full((20, 20), 128.0)
    assert otsu_threshold(img) == 128
    assert not binarize(img).any()


def test_histogram_counts():
    hist = histogram(np.array([[0, 0, 255], [128, 255, 0]]))
    assert hist.shape == (256,) and hist[0] == 3 and hist[128] == 1 and hist[255] == 2
    assert hist.sum() == 6


def test_between_class_variance_peaks_at_threshold():
    img, _ = bimodal()
    var = between_class_variance(histogram(img))
    assert var.shape == (256,) and int(np.argmax(var)) == otsu_threshold(img)
    assert var[0] == 0 and var[255] == 0


def test_explicit_threshold_and_invert():
    img = np.array([[10.0, 200.0], [50.0, 250.0]])
    assert binarize(img, 100).tolist() == [[False, True], [False, True]]
    assert binarize(img, 100, invert=True).tolist() == [[True, False], [True, False]]


def test_class_statistics():
    img, discs = bimodal()
    stats = class_statistics(img)
    assert stats["foreground"]["count"] == int(binarize(img).sum())
    assert stats["background"]["mean"] == pytest.approx(40, abs=3)
    assert stats["foreground"]["mean"] == pytest.approx(200, abs=3)
    assert 0.9 < stats["separability"] <= 1.0
    frac = stats["foreground"]["fraction"] + stats["background"]["fraction"]
    assert frac == pytest.approx(1.0)


def test_rgb_input():
    img, _ = bimodal()
    rgb = np.stack([img] * 3, axis=-1)
    assert otsu_threshold(rgb) == otsu_threshold(img)


def test_uint8_input():
    img, _ = bimodal()
    assert otsu_threshold(img.astype(np.uint8)) == otsu_threshold(img)


def test_rejects_out_of_range_and_bad_shapes():
    for bad in (np.full((5, 5), 300.0), np.full((5, 5), -1.0),
                np.zeros((5,)), np.zeros((0, 5)), np.full((5, 5), np.nan)):
        with pytest.raises(ValueError):
            otsu_threshold(bad)


def test_rejects_bad_threshold_and_hist():
    img, _ = bimodal()
    for bad in (-1, 256, "x"):
        with pytest.raises(ValueError):
            binarize(img, bad)
    with pytest.raises(ValueError):
        between_class_variance(np.zeros(100))
    with pytest.raises(ValueError):
        between_class_variance(np.zeros(256))
