"""Tests for poisson_blending."""

import numpy as np
import pytest

from poisson_blending.model import naive_paste, poisson_blend, seam_error
from poisson_blending.demo import make_scene


def test_output_shape_and_inputs_unchanged():
    target, source, top_left, disc = make_scene()
    target_before = target.copy()
    source_before = source.copy()
    blended = poisson_blend(target, source, top_left, mask=disc)
    assert blended.shape == target.shape
    assert np.array_equal(target, target_before)
    assert np.array_equal(source, source_before)


def test_poisson_beats_naive_on_seam():
    target, source, top_left, disc = make_scene()
    blended = poisson_blend(target, source, top_left, mask=disc)
    pasted = naive_paste(target, source, top_left, mask=disc)
    assert seam_error(blended, target, top_left, disc) < \
        seam_error(pasted, target, top_left, disc)


def test_constant_patch_on_constant_target_is_unchanged():
    target = np.full((20, 20), 100.0)
    source = np.full((6, 6), 100.0)
    blended = poisson_blend(target, source, (5, 5))
    assert np.allclose(blended, target, atol=1e-6)


def test_constant_source_shifts_to_target_level():
    # A flat source patch blended onto a flat but different target
    # takes the target's level (gradients are zero, boundary matches).
    target = np.full((20, 20), 50.0)
    source = np.full((6, 6), 200.0)
    blended = poisson_blend(target, source, (5, 5))
    assert np.allclose(blended[5:11, 5:11], 50.0, atol=1e-6)


def test_empty_mask_returns_target_copy():
    target, source, top_left, _ = make_scene()
    blended = poisson_blend(target, source, top_left,
                            mask=np.zeros(source.shape, dtype=bool))
    assert np.array_equal(blended, target)
    assert blended is not target


def test_patch_overflow_raises():
    target = np.zeros((10, 10))
    source = np.zeros((6, 6))
    with pytest.raises(ValueError, match="overflows"):
        poisson_blend(target, source, (6, 0))
    with pytest.raises(ValueError, match="overflows"):
        poisson_blend(target, source, (0, 6))


def test_negative_top_left_raises():
    target = np.zeros((10, 10))
    source = np.zeros((4, 4))
    with pytest.raises(ValueError, match="must not be negative"):
        poisson_blend(target, source, (-1, 0))


def test_mask_shape_mismatch_raises():
    target, source, top_left, _ = make_scene()
    with pytest.raises(ValueError, match="does not match"):
        poisson_blend(target, source, top_left,
                      mask=np.zeros((5, 5), dtype=bool))


def test_non_2d_input_raises():
    with pytest.raises(ValueError, match="2-D"):
        poisson_blend(np.zeros((5, 5, 3)), np.zeros((3, 3)), (0, 0))


def test_seam_error_empty_mask_raises():
    target, source, top_left, _ = make_scene()
    blended = poisson_blend(target, source, top_left)
    with pytest.raises(ValueError, match="no boundary"):
        seam_error(blended, target, top_left,
                   np.zeros(source.shape, dtype=bool))


def test_seam_error_full_mask_measures_patch_edge():
    target, source, top_left, _ = make_scene()
    blended = poisson_blend(target, source, top_left)
    error = seam_error(blended, target, top_left,
                       np.ones(source.shape, dtype=bool))
    assert error >= 0.0


def test_naive_paste_matches_source_inside_mask():
    target, source, top_left, disc = make_scene()
    pasted = naive_paste(target, source, top_left, mask=disc)
    region = pasted[top_left[0]:top_left[0] + 24,
                    top_left[1]:top_left[1] + 24]
    assert np.allclose(region[disc], source[disc])
    assert np.array_equal(pasted[0:5, 0:5], target[0:5, 0:5])
