import numpy as np
import pytest

from canny_edge_detector import (
    CannyEdgeDetector, detect_edges, gaussian_blur, gaussian_kernel,
    hysteresis, non_maximum_suppression, sobel_gradients,
)


def step_image():
    img = np.zeros((40, 60))
    img[:, 30:] = 255
    return img


def test_gaussian_kernel_normalised_and_symmetric():
    k = gaussian_kernel(1.5)
    assert k.sum() == pytest.approx(1.0)
    assert np.allclose(k, k[::-1]) and k.argmax() == len(k) // 2


def test_gaussian_kernel_rejects_bad_sigma():
    for bad in (0, -1, np.nan, "x"):
        with pytest.raises(ValueError):
            gaussian_kernel(bad)


def test_blur_preserves_constant_image():
    assert np.allclose(gaussian_blur(np.full((10, 12), 77.0), 2.0), 77.0)


def test_sobel_on_vertical_step():
    gx, gy, mag, angle = sobel_gradients(step_image())
    assert gx[20, 29] > 0 and abs(gy[20, 29]) < 1e-9
    assert mag.max() == pytest.approx(4 * 255)
    assert angle[20, 29] == pytest.approx(0.0)


def test_flat_image_has_no_edges():
    assert not detect_edges(np.full((30, 30), 100.0)).any()


def test_vertical_step_edge_is_thin_and_located():
    edges = detect_edges(step_image())
    cols = np.nonzero(edges.any(axis=0))[0]
    assert len(cols) <= 2 and all(abs(c - 29.5) <= 1.5 for c in cols)
    assert edges.sum() >= 35


def test_rectangle_outline_detected():
    img = np.zeros((50, 70)); img[10:40, 15:55] = 200
    edges = detect_edges(img)
    assert edges.sum() > 120  # perimeter ~ 2*(30+40)
    # edge sits in the 1px band either side of the true border
    assert edges[9:12, 15:55].any(axis=0).sum() > 30
    assert edges[10:40, 14:17].any(axis=1).sum() > 20


def test_rgb_input_matches_grayscale_of_white():
    rgb = np.zeros((40, 60, 3)); rgb[:, 30:] = 255
    assert np.array_equal(detect_edges(rgb), detect_edges(step_image()))


def test_nms_keeps_only_local_maximum():
    mag = np.zeros((5, 9)); mag[2, 3:6] = [10, 50, 10]
    out = non_maximum_suppression(mag, np.zeros((5, 9)))
    assert out[2, 4] == 50 and out.sum() == 50


def test_hysteresis_keeps_connected_weak_drops_isolated():
    mag = np.zeros((10, 10))
    mag[5, 2] = 200; mag[5, 3] = 80; mag[5, 4] = 80  # connected weak chain
    mag[1, 8] = 80                                    # isolated weak
    edges = hysteresis(mag, 50, 150)
    assert edges[5, 2:5].all() and not edges[1, 8]


def test_hysteresis_rejects_inverted_thresholds():
    with pytest.raises(ValueError):
        hysteresis(np.zeros((5, 5)), 200, 100)


def test_detector_validates_parameters():
    with pytest.raises(ValueError):
        CannyEdgeDetector(sigma=0)
    with pytest.raises(ValueError):
        CannyEdgeDetector(low_threshold=300, high_threshold=100)


def test_rejects_bad_images():
    for bad in (np.zeros((2, 2)), np.zeros((10,)), np.full((10, 10), np.inf),
                np.zeros((10, 10, 4)), np.array([["a"] * 5] * 5)):
        with pytest.raises(ValueError):
            detect_edges(bad)


def test_higher_thresholds_give_fewer_edges():
    rng = np.random.default_rng(0)
    img = np.clip(step_image() + rng.normal(0, 15, (40, 60)), 0, 255)
    loose = detect_edges(img, low_threshold=10, high_threshold=30).sum()
    strict = detect_edges(img, low_threshold=200, high_threshold=400).sum()
    assert loose > strict > 0
