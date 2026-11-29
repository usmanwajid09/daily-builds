"""Tests for sauvola_threshold."""
import numpy as np
import pytest

from sauvola_threshold.sauvola import (
    binarize,
    local_mean_std,
    sauvola_threshold,
)


def make_document():
    """60x80 page: gradient 255 -> 90 with dark text bars."""
    rows, cols = 60, 80
    img = np.linspace(255, 90, cols)[None, :].repeat(rows, axis=0)
    truth = np.zeros((rows, cols), dtype=bool)
    for line in range(3):
        r = 10 + line * 16
        img[r : r + 5, 10:60] = 30.0
        truth[r : r + 5, 10:60] = True
    return img, truth


def test_uniform_image_has_no_ink():
    assert not binarize(np.full((30, 30), 200.0)).any()


def test_dark_dot_detected_on_white():
    img = np.full((31, 31), 255.0)
    img[15, 15] = 0.0
    binary = binarize(img, window_size=15)
    assert binary[15, 15]
    assert not binary[0, 0]


def test_document_accuracy_high():
    img, truth = make_document()
    binary, _ = sauvola_threshold(img, window_size=15)
    assert float(np.mean(binary == truth)) > 0.95


def test_beats_global_threshold_on_gradient():
    img, truth = make_document()
    sauvola_acc = float(np.mean(sauvola_threshold(img, window_size=15)[0] == truth))
    global_acc = float(np.mean((img < 128.0) == truth))
    assert sauvola_acc > global_acc


def test_threshold_map_shape_matches_image():
    img, _ = make_document()
    _, threshold = sauvola_threshold(img)
    assert threshold.shape == img.shape


def test_threshold_values_in_range():
    img, _ = make_document()
    _, threshold = sauvola_threshold(img)
    assert np.all(threshold >= 0) and np.all(threshold <= 255)


def test_local_mean_std_on_uniform():
    mean, std = local_mean_std(np.full((20, 20), 100.0), window_size=5)
    assert np.allclose(mean[5:-5, 5:-5], 100.0)
    assert np.allclose(std, 0.0)


def test_local_mean_std_detects_local_variance():
    img = np.zeros((21, 21))
    img[10, 10] = 255.0
    _, std = local_mean_std(img, window_size=5)
    assert std[10, 10] > std[0, 0]


def test_binarize_returns_bool_array():
    assert binarize(np.full((20, 20), 128.0)).dtype == bool


def test_even_window_raises():
    with pytest.raises(ValueError):
        sauvola_threshold(np.zeros((20, 20)), window_size=4)


def test_window_too_small_raises():
    with pytest.raises(ValueError):
        sauvola_threshold(np.zeros((20, 20)), window_size=1)


def test_negative_k_raises():
    with pytest.raises(ValueError):
        sauvola_threshold(np.zeros((20, 20)), k=-0.1)


def test_non_positive_R_raises():
    with pytest.raises(ValueError):
        sauvola_threshold(np.zeros((20, 20)), R=0)


def test_1d_image_raises():
    with pytest.raises(ValueError):
        sauvola_threshold(np.zeros(20))


def test_window_larger_than_image_still_works():
    binary, threshold = sauvola_threshold(np.full((10, 10), 200.0), window_size=21)
    assert binary.shape == (10, 10)
    assert threshold.shape == (10, 10)


def test_higher_k_detects_less_ink():
    img, _ = make_document()
    low_k = binarize(img, k=0.2).sum()
    high_k = binarize(img, k=0.9).sum()
    assert high_k <= low_k
