import numpy as np
import pytest

from structure_tensor.structure_tensor import (
    coherence_map,
    eigenvalues,
    harris_response,
    image_gradients,
    orientation_map,
    shi_tomasi_response,
    structure_tensor,
)
from structure_tensor.demo import make_test_image


def _vertical_edge(shape=(40, 40)):
    image = np.zeros(shape)
    image[:, shape[1] // 2:] = 1.0
    return image


def test_flat_image_has_zero_gradients_and_tensor():
    image = np.full((20, 20), 0.5)
    gx, gy = image_gradients(image)
    assert np.allclose(gx, 0) and np.allclose(gy, 0)
    for component in structure_tensor(image):
        assert np.allclose(component, 0)


def test_vertical_edge_gradient_along_x():
    gx, gy = image_gradients(_vertical_edge())
    assert gx[20, 19] > 0.4  # Sobel-normalised unit step peaks at 0.5
    assert np.allclose(gy[20, :], 0, atol=1e-9)


def test_horizontal_edge_gradient_along_y():
    gx, gy = image_gradients(_vertical_edge().T.copy())
    assert gy[19, 20] > 0.4
    assert np.allclose(gx[:, 20], 0, atol=1e-9)


def test_eigenvalues_known_matrix():
    # S = [[2, 0], [0, 1]] everywhere -> eigenvalues 2 and 1.
    shape = (5, 5)
    lambda1, lambda2 = eigenvalues(
        np.full(shape, 2.0), np.zeros(shape), np.full(shape, 1.0))
    assert np.allclose(lambda1, 2.0)
    assert np.allclose(lambda2, 1.0)


def test_eigenvalues_ordered_and_nonnegative():
    rng = np.random.default_rng(0)
    image = rng.random((30, 30))
    lambda1, lambda2 = eigenvalues(*structure_tensor(image, sigma=1.0))
    assert (lambda1 >= lambda2).all()
    assert (lambda2 >= 0).all()


def test_edge_has_one_large_eigenvalue():
    lambda1, lambda2 = eigenvalues(*structure_tensor(_vertical_edge(), sigma=1.0))
    assert lambda1[20, 20] > 0.05
    assert lambda2[20, 20] < 1e-6


def test_corner_has_two_large_eigenvalues():
    image = make_test_image()
    lambda1, lambda2 = eigenvalues(*structure_tensor(image, sigma=1.5))
    # Near the rectangle corner (20, 30) both eigenvalues are large.
    patch = lambda2[17:24, 27:34]
    assert patch.max() > 0.005
    assert lambda1[20, 50] > 0.05  # straight top edge
    assert lambda2[20, 50] < lambda2[17:24, 27:34].max()


def test_harris_peaks_at_corner_not_edge_or_flat():
    image = make_test_image()
    harris = harris_response(image, sigma=1.5)
    row, col = np.unravel_index(np.argmax(harris), harris.shape)
    assert abs(row - 20) <= 3 and abs(col - 30) <= 3 or \
        abs(row - 20) <= 3 and abs(col - 74) <= 3 or \
        abs(row - 59) <= 3 and abs(col - 30) <= 3 or \
        abs(row - 59) <= 3 and abs(col - 74) <= 3
    assert harris.max() > 0
    assert abs(harris[5, 5]) < 1e-9  # flat


def test_shi_tomasi_is_min_eigenvalue():
    image = make_test_image()
    _, lambda2 = eigenvalues(*structure_tensor(image, sigma=1.5))
    assert np.allclose(shi_tomasi_response(image, sigma=1.5), lambda2)
    assert shi_tomasi_response(image, sigma=1.5).max() > 0.005


def test_coherence_near_one_on_straight_edge():
    coherence = coherence_map(_vertical_edge(), sigma=1.0)
    assert coherence[20, 20] > 0.99


def test_coherence_zero_on_flat():
    assert np.allclose(coherence_map(np.full((15, 15), 0.3)), 0)


def test_coherence_invariant_to_amplitude():
    image = make_test_image()
    assert np.allclose(coherence_map(image, 1.5),
                       coherence_map((image * 255).astype(np.uint8), 1.5),
                       atol=1e-6)


def test_orientation_vertical_and_horizontal_edges():
    vertical = orientation_map(_vertical_edge(), sigma=1.0)
    assert abs(vertical[20, 20]) < 0.05  # gradients along x
    horizontal = orientation_map(_vertical_edge().T.copy(), sigma=1.0)
    assert abs(abs(horizontal[20, 20]) - np.pi / 2) < 0.05


def test_tensor_components_symmetric_shapes():
    sxx, sxy, syy = structure_tensor(make_test_image(), sigma=2.0)
    assert sxx.shape == sxy.shape == syy.shape == (80, 100)
    assert (sxx >= 0).all() and (syy >= 0).all()


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        structure_tensor(np.zeros((10, 10, 3)))
    with pytest.raises(ValueError):
        structure_tensor(np.zeros((10, 10)), sigma=0)
    with pytest.raises(ValueError):
        harris_response(np.zeros((10, 10)), k=0.9)
    with pytest.raises(ValueError):
        eigenvalues(np.zeros((3, 3)), np.zeros((4, 4)), np.zeros((3, 3)))
    with pytest.raises(ValueError):
        image_gradients(np.array([[np.inf, 0.0]]))
