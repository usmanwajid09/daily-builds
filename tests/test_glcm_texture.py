"""Tests for glcm_texture."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from glcm_texture.glcm_texture import compute_glcm, glcm_features, texture_features


def test_glcm_normalised_and_symmetric():
    img = np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1]], dtype=float)
    g = compute_glcm(img, levels=3)
    assert g.shape == (3, 3)
    assert g.sum() == pytest.approx(1.0)
    assert np.allclose(g, g.T)


def test_constant_image():
    g = compute_glcm(np.ones((4, 4)), levels=4)
    assert g[0, 0] == 1.0
    f = glcm_features(g)
    assert f["contrast"] == 0 and f["homogeneity"] == 1.0
    assert f["energy"] == 1.0 and f["entropy"] == 0


def test_checkerboard_high_contrast():
    checker = (np.indices((16, 16)).sum(axis=0) % 2).astype(float)
    smooth = np.tile(np.linspace(0, 1, 16), (16, 1))
    assert texture_features(checker, 8)["contrast"] > texture_features(smooth, 8)["contrast"]
    assert texture_features(smooth, 8)["homogeneity"] > texture_features(checker, 8)["homogeneity"]


def test_features_keys_and_ranges():
    rng = np.random.default_rng(0)
    f = texture_features(rng.random((20, 20)), levels=8)
    assert set(f) == {"contrast", "dissimilarity", "homogeneity", "asm",
                      "energy", "entropy", "correlation"}
    assert 0 < f["homogeneity"] <= 1 and 0 < f["energy"] <= 1
    assert -1 <= f["correlation"] <= 1 and f["entropy"] > 0


def test_offset_direction_matters():
    stripes = np.tile([0.0, 1.0], (8, 4))  # vertical stripes
    horiz = glcm_features(compute_glcm(stripes, 2, (0, 1)))
    vert = glcm_features(compute_glcm(stripes, 2, (1, 0)))
    assert horiz["contrast"] > vert["contrast"]


def test_validation():
    with pytest.raises(ValueError):
        compute_glcm(np.zeros((3, 3, 3)))
    with pytest.raises(ValueError):
        compute_glcm(np.zeros((3, 3)), levels=1)
    with pytest.raises(ValueError):
        compute_glcm(np.zeros((3, 3)), offset=(0, 0))
    with pytest.raises(ValueError):
        compute_glcm(np.zeros((3, 3)), offset=(0, 5))
    with pytest.raises(ValueError):
        glcm_features(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        texture_features(np.zeros((4, 4)), offsets=())
