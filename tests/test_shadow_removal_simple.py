"""Tests for shadow_removal_simple (detection + illumination scaling)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from shadow_removal_simple import (
    detect_shadow,
    evaluate_shadow,
    make_synthetic_scene,
    remove_shadow,
)


def test_scene_shapes_and_types():
    shadowed, mask, original = make_synthetic_scene(128)
    assert shadowed.shape == original.shape == (128, 128, 3)
    assert shadowed.dtype == original.dtype == np.uint8
    assert mask.shape == (128, 128) and mask.dtype == bool
    assert 0.2 < mask.mean() < 0.8


def test_shadow_darkens_pixels():
    shadowed, mask, original = make_synthetic_scene(128)
    assert shadowed[mask].mean() < original[mask].mean()
    assert np.array_equal(shadowed[~mask], original[~mask])


def test_detection_iou_high():
    shadowed, true_mask, _ = make_synthetic_scene(128)
    mask = detect_shadow(shadowed)
    iou = np.logical_and(mask, true_mask).sum() / np.logical_or(mask, true_mask).sum()
    assert iou > 0.9


def test_no_shadow_scene_detects_nothing():
    _, _, original = make_synthetic_scene(128)
    assert not detect_shadow(original).any()


def test_removal_reduces_mae():
    shadowed, true_mask, original = make_synthetic_scene(128)
    mask = detect_shadow(shadowed)
    corrected = remove_shadow(shadowed, mask)
    scores = evaluate_shadow(mask, true_mask, corrected, original, shadowed)
    assert scores["mae_after"] < scores["mae_before"] / 3
    assert scores["iou"] > 0.9


def test_removal_leaves_lit_pixels_unchanged():
    shadowed, true_mask, _ = make_synthetic_scene(128)
    corrected = remove_shadow(shadowed, true_mask)
    assert np.array_equal(corrected[~true_mask], shadowed[~true_mask])
    assert corrected[true_mask].mean() > shadowed[true_mask].mean()


def test_explicit_scale():
    img = np.full((8, 8, 3), 50, dtype=np.uint8)
    mask = np.zeros((8, 8), dtype=bool)
    mask[:4] = True
    out = remove_shadow(img, mask, scale=2.0)
    assert (out[:4] == 100).all() and (out[4:] == 50).all()


def test_empty_mask_is_noop():
    shadowed, _, _ = make_synthetic_scene(64)
    out = remove_shadow(shadowed, np.zeros((64, 64), dtype=bool))
    assert np.array_equal(out, shadowed)


@pytest.mark.parametrize(
    "call",
    [
        lambda: make_synthetic_scene(8),
        lambda: make_synthetic_scene(64, alpha=1.5),
        lambda: make_synthetic_scene(64, ambient=(1, 2)),
        lambda: detect_shadow(np.zeros((8, 8))),
        lambda: detect_shadow(np.zeros((8, 8, 3)), darkness_ratio=1.5),
        lambda: detect_shadow(np.full((8, 8, 3), 300.0)),
        lambda: remove_shadow(np.zeros((8, 8, 3), np.uint8), np.zeros((4, 4), bool)),
        lambda: remove_shadow(np.zeros((8, 8, 3), np.uint8),
                              np.zeros((8, 8), bool), scale=-1),
        lambda: remove_shadow(np.full((8, 8, 3), 50, np.uint8),
                              np.ones((8, 8), bool)),
        lambda: evaluate_shadow(np.zeros((4, 4), bool), np.zeros((5, 5), bool),
                                np.zeros((4, 4, 3)), np.zeros((4, 4, 3)),
                                np.zeros((4, 4, 3))),
    ],
)
def test_validation_errors(call):
    with pytest.raises(ValueError):
        call()
