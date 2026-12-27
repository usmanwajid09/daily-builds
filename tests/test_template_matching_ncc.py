import numpy as np
import pytest
from template_matching_ncc.template_matching_ncc import (
    find_best_match, match_template, ncc_score_map, top_matches)

def _scene(seed=0):
    rng = np.random.default_rng(seed)
    img = rng.random((40, 50)) * 0.3
    tpl = rng.random((8, 10)) * 0.6 + 0.2
    img[17:25, 23:33] = tpl
    return img, tpl

def test_finds_planted_template():
    img, tpl = _scene()
    r, c, s = match_template(img, tpl)
    assert (r, c) == (17, 23) and s == pytest.approx(1.0)

def test_score_map_shape():
    img, tpl = _scene()
    assert ncc_score_map(img, tpl).shape == (33, 41)

def test_scores_in_range():
    img, tpl = _scene(1)
    s = ncc_score_map(img, tpl)
    assert s.min() >= -1.0 and s.max() <= 1.0

def test_brightness_invariance():
    img, tpl = _scene(2)
    img[17:25, 23:33] = np.clip(tpl * 0.5 + 0.3, 0, 1)
    r, c, s = match_template(img, tpl)
    assert (r, c) == (17, 23) and s > 0.999

def test_template_equals_image():
    rng = np.random.default_rng(3); img = rng.random((12, 12))
    assert match_template(img, img) == (0, 0, pytest.approx(1.0))

def test_template_too_big():
    with pytest.raises(ValueError):
        match_template(np.zeros((10, 10)), np.random.default_rng(0).random((11, 5)))

def test_constant_template_raises():
    with pytest.raises(ValueError):
        match_template(np.zeros((10, 10)), np.full((3, 3), 0.5))

def test_invalid_values():
    with pytest.raises(ValueError):
        match_template(np.full((10, 10), 2.0), np.random.default_rng(0).random((3, 3)))
    with pytest.raises(ValueError):
        match_template(np.zeros((10, 10, 3)), np.random.default_rng(0).random((3, 3)))

def test_find_best_match_dict():
    img, tpl = _scene(4)
    best = find_best_match(img, tpl)
    assert (best["row"], best["col"]) == (17, 23)
    assert best["score_map"].shape == (33, 41)

def test_top_matches_two_copies():
    img, tpl = _scene(5)
    img[2:10, 2:12] = tpl
    tops = top_matches(img, tpl, k=2, min_distance=8)
    assert {(r, c) for r, c, _ in tops} == {(17, 23), (2, 2)}

def test_top_matches_invalid_k():
    img, tpl = _scene()
    with pytest.raises(ValueError): top_matches(img, tpl, k=0)

def test_uint8_input():
    rng = np.random.default_rng(6)
    img = (rng.random((30, 30)) * 80).astype(np.uint8)
    tpl = (rng.random((6, 6)) * 200 + 30).astype(np.uint8)
    img[10:16, 12:18] = tpl
    r, c, s = match_template(img, tpl)
    assert (r, c) == (10, 12) and s == pytest.approx(1.0)

def test_constant_image_patch_scores_zero():
    img = np.full((20, 20), 0.4)
    tpl = np.random.default_rng(7).random((5, 5))
    assert np.allclose(ncc_score_map(img, tpl), 0)
