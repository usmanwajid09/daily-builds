import numpy as np
import pytest

from haralick_features.haralick import (
    compute_features,
    glcm,
    haralick_features,
    quantize_image,
)
from haralick_features.demo import make_textures

EXPECTED_KEYS = {"contrast", "dissimilarity", "homogeneity", "energy",
                 "asm", "correlation", "entropy", "max_probability",
                 "mean", "std"}


def test_quantize_float_levels():
    image = np.array([[0.0, 0.5], [0.99, 1.0]])
    assert quantize_image(image, levels=4).tolist() == [[0, 2], [3, 3]]


def test_quantize_uint8_levels():
    image = np.array([[0, 128], [255, 64]], dtype=np.uint8)
    assert quantize_image(image, levels=4).tolist() == [[0, 2], [3, 1]]


def test_quantize_rejects_out_of_range():
    with pytest.raises(ValueError):
        quantize_image(np.array([[0.0, 1.5]]), levels=4)
    with pytest.raises(ValueError):
        quantize_image(np.array([[0, 200]]), levels=4)  # int, not uint8/float
    with pytest.raises(ValueError):
        quantize_image(np.zeros((4, 4)), levels=1)


def test_glcm_known_matrix():
    quantized = np.array([[0, 1], [0, 1]])
    matrix = glcm(quantized, levels=2, distance=1, angle=0)
    assert np.allclose(matrix, [[0.0, 0.5], [0.5, 0.0]])


def test_glcm_symmetric_and_normed_by_default():
    rng = np.random.default_rng(0)
    quantized = rng.integers(0, 8, size=(20, 20))
    matrix = glcm(quantized, levels=8, distance=2, angle=45)
    assert np.allclose(matrix, matrix.T)
    assert matrix.sum() == pytest.approx(1.0)


def test_glcm_unnormed_counts():
    quantized = np.array([[0, 1], [0, 1]])
    matrix = glcm(quantized, levels=2, angle=0, symmetric=False, normed=False)
    assert matrix.tolist() == [[0.0, 2.0], [0.0, 0.0]]


def test_glcm_angle_90_vertical_pairs():
    quantized = np.array([[0, 0], [1, 1]])
    matrix = glcm(quantized, levels=2, distance=1, angle=90)
    assert np.allclose(matrix, [[0.0, 0.5], [0.5, 0.0]])
    # Horizontally this image is constant per row: diagonal only.
    horizontal = glcm(quantized, levels=2, distance=1, angle=0)
    assert np.allclose(horizontal, [[0.5, 0.0], [0.0, 0.5]])


def test_features_of_alternating_matrix():
    features = haralick_features(np.array([[0.0, 0.5], [0.5, 0.0]]))
    assert set(features) == EXPECTED_KEYS
    assert features["contrast"] == pytest.approx(1.0)
    assert features["dissimilarity"] == pytest.approx(1.0)
    assert features["homogeneity"] == pytest.approx(0.5)
    assert features["energy"] == pytest.approx(np.sqrt(0.5))
    assert features["correlation"] == pytest.approx(-1.0)
    assert features["entropy"] == pytest.approx(1.0)


def test_features_of_constant_texture():
    quantized = np.full((10, 10), 3)
    features = haralick_features(glcm(quantized, levels=8))
    assert features["contrast"] == pytest.approx(0.0)
    assert features["homogeneity"] == pytest.approx(1.0)
    assert features["energy"] == pytest.approx(1.0)
    assert features["correlation"] == pytest.approx(1.0)
    assert features["entropy"] == pytest.approx(0.0)
    assert features["mean"] == pytest.approx(3.0)


def test_raw_counts_normalised_internally():
    counts = np.array([[0.0, 50.0], [50.0, 0.0]])
    probs = np.array([[0.0, 0.5], [0.5, 0.0]])
    assert haralick_features(counts) == haralick_features(probs)


def test_checkerboard_more_contrast_than_smooth():
    textures = make_textures()
    smooth = compute_features(textures["smooth gradient"], levels=16)
    checker = compute_features(textures["checkerboard"], levels=16)
    assert checker["contrast"] > smooth["contrast"]
    assert smooth["homogeneity"] > checker["homogeneity"]


def test_random_texture_high_entropy():
    textures = make_textures()
    random_f = compute_features(textures["random noise"], levels=16)
    checker_f = compute_features(textures["checkerboard"], levels=16)
    assert random_f["entropy"] > checker_f["entropy"]
    assert random_f["energy"] < checker_f["energy"]


def test_compute_features_uint8_and_keys():
    image = (make_textures()["checkerboard"] * 255).astype(np.uint8)
    features = compute_features(image, levels=8, distances=(1, 2))
    assert set(features) == EXPECTED_KEYS
    assert all(np.isfinite(v) for v in features.values())


def test_glcm_invalid_inputs_raise():
    with pytest.raises(ValueError):
        glcm(np.array([[0, 5]]), levels=4)  # value out of range
    with pytest.raises(ValueError):
        glcm(np.array([[0.0, 0.5]]), levels=4)  # not quantised
    with pytest.raises(ValueError):
        glcm(np.zeros((4, 4), dtype=int), levels=4, angle=30)
    with pytest.raises(ValueError):
        glcm(np.zeros((4, 4), dtype=int), levels=4, distance=0)
    with pytest.raises(ValueError):
        glcm(np.zeros((2, 2), dtype=int), levels=4, distance=5)


def test_haralick_invalid_matrix_raises():
    with pytest.raises(ValueError):
        haralick_features(np.zeros((3, 4)))
    with pytest.raises(ValueError):
        haralick_features(np.zeros((4, 4)))  # zero sum
    with pytest.raises(ValueError):
        haralick_features(np.array([[1.0, -1.0], [0.0, 1.0]]))
    with pytest.raises(ValueError):
        compute_features(np.zeros((10, 10)), distances=())
