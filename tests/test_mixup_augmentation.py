"""Tests for mixup_augmentation (mixup/cutmix, soft labels, validation)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from mixup_augmentation.mixup_augmentation import (
    cutmix,
    mixup,
    one_hot,
    sample_lambda,
)

X = np.arange(24, dtype=float).reshape(6, 4)
Y = np.array([0, 1, 2, 1, 0, 2])


def test_one_hot_basic_and_num_classes():
    out = one_hot([0, 2, 1])
    assert out.shape == (3, 3)
    assert out.tolist() == [[1, 0, 0], [0, 0, 1], [0, 1, 0]]
    assert one_hot([1], num_classes=4).tolist() == [[0, 1, 0, 0]]
    assert one_hot([0.0, 1.0]).shape == (2, 2)  # whole-number floats ok


def test_one_hot_invalid():
    for bad in ([-1, 0], [0.5, 1], [], [[0, 1]], ["a"]):
        with pytest.raises(ValueError):
            one_hot(bad)
    with pytest.raises(ValueError):
        one_hot([0, 2], num_classes=2)
    with pytest.raises(ValueError):
        one_hot([0], num_classes=0)


def test_sample_lambda_folded_and_seeded():
    for seed in range(20):
        lam = sample_lambda(0.2, seed=seed)
        assert 0.5 <= lam <= 1.0
    assert sample_lambda(0.4, seed=42) == sample_lambda(0.4, seed=42)
    rng = np.random.default_rng(1)
    assert 0.5 <= sample_lambda(1.0, seed=rng) <= 1.0


def test_sample_lambda_invalid():
    for bad_alpha in (0, -1, "x", None, True, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            sample_lambda(bad_alpha, seed=0)
    for bad_seed in (-1, 1.5, "42"):
        with pytest.raises(ValueError):
            sample_lambda(0.2, seed=bad_seed)


def test_mixup_shapes_soft_labels_and_perm():
    X_mixed, y_soft, lam, perm = mixup(X, Y, alpha=0.4, seed=3)
    assert X_mixed.shape == X.shape
    assert y_soft.shape == (6, 3)
    assert np.allclose(y_soft.sum(axis=1), 1.0)
    assert 0.5 <= lam <= 1.0
    assert sorted(perm.tolist()) == list(range(6))


def test_mixup_is_exact_convex_combination():
    X_mixed, y_soft, lam, perm = mixup(X, Y, alpha=0.4, seed=3)
    assert np.allclose(X_mixed, lam * X + (1 - lam) * X[perm])
    hard = one_hot(Y)
    assert np.allclose(y_soft, lam * hard + (1 - lam) * hard[perm])
    # Mixed points lie between their two parents elementwise.
    lo = np.minimum(X, X[perm])
    hi = np.maximum(X, X[perm])
    assert np.all(X_mixed >= lo - 1e-9) and np.all(X_mixed <= hi + 1e-9)


def test_mixup_seeded_reproducible():
    a = mixup(X, Y, alpha=0.2, seed=9)
    b = mixup(X, Y, alpha=0.2, seed=9)
    assert np.array_equal(a[0], b[0]) and a[2] == b[2]
    assert np.array_equal(a[3], b[3])


def test_mixup_accepts_soft_labels_and_num_classes():
    soft = np.array([[0.9, 0.1], [0.2, 0.8], [0.5, 0.5],
                     [1.0, 0.0], [0.0, 1.0], [0.3, 0.7]])
    _, y_soft, lam, perm = mixup(X, soft, alpha=1.0, seed=0)
    assert np.allclose(y_soft, lam * soft + (1 - lam) * soft[perm])
    _, wide, _, _ = mixup(X, Y, alpha=1.0, seed=0, num_classes=5)
    assert wide.shape == (6, 5)
    assert np.allclose(wide[:, 3:], 0.0)


def test_mixup_image_batch_and_no_mutation():
    images = np.random.default_rng(0).random((4, 5, 5, 3))
    original = images.copy()
    mixed, y_soft, lam, perm = mixup(images, [0, 1, 0, 1], seed=1)
    assert mixed.shape == images.shape and y_soft.shape == (4, 2)
    assert np.array_equal(images, original)


def test_mixup_invalid_X():
    with pytest.raises(ValueError):
        mixup(np.zeros((1, 4)), [0])               # need >= 2 examples
    with pytest.raises(ValueError):
        mixup(np.zeros(4), [0, 1, 0, 1])           # 1-D
    bad = X.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        mixup(bad, Y)
    with pytest.raises(ValueError):
        mixup(X, Y, alpha=0)


def test_mixup_invalid_y():
    with pytest.raises(ValueError):
        mixup(X, [0, 1])                            # length mismatch
    with pytest.raises(ValueError):
        mixup(X, [0, 1, 2, 1, 0, -1])              # negative label
    with pytest.raises(ValueError):
        mixup(X, np.full((6, 3), 0.5))              # rows sum to 1.5
    with pytest.raises(ValueError):
        mixup(X, np.array([[1.2, -0.2]] * 6))       # negative soft entry
    with pytest.raises(ValueError):
        mixup(X, Y, num_classes=2)                  # label 2 needs 3


def _images():
    rng = np.random.default_rng(5)
    return rng.random((4, 10, 12)), np.array([0, 1, 2, 3])


def test_cutmix_patch_comes_from_partner():
    images, labels = _images()
    original = images.copy()
    mixed, y_soft, kept, perm, (r0, r1, c0, c1) = cutmix(
        images, labels, alpha=1.0, seed=7)
    assert mixed.shape == images.shape
    assert 0 <= r0 <= r1 <= 10 and 0 <= c0 <= c1 <= 12
    outside = np.ones((10, 12), dtype=bool)
    outside[r0:r1, c0:c1] = False
    assert np.array_equal(mixed[:, outside], images[:, outside])
    assert np.array_equal(mixed[:, r0:r1, c0:c1],
                          images[perm][:, r0:r1, c0:c1])
    assert np.array_equal(images, original)  # input untouched
    assert kept == pytest.approx(1 - (r1 - r0) * (c1 - c0) / 120)


def test_cutmix_label_weight_matches_kept_area():
    images, labels = _images()
    _, y_soft, kept, perm, _ = cutmix(images, labels, alpha=1.0, seed=7)
    hard = one_hot(labels)
    assert np.allclose(y_soft, kept * hard + (1 - kept) * hard[perm])
    assert np.allclose(y_soft.sum(axis=1), 1.0)
    assert 0.0 <= kept <= 1.0


def test_cutmix_colour_images_and_seeded():
    images = np.random.default_rng(2).random((3, 8, 8, 3))
    a = cutmix(images, [0, 1, 2], seed=11)
    b = cutmix(images, [0, 1, 2], seed=11)
    assert a[0].shape == images.shape
    assert np.array_equal(a[0], b[0]) and a[4] == b[4] and a[2] == b[2]


def test_cutmix_invalid():
    images, labels = _images()
    with pytest.raises(ValueError):
        cutmix(X, Y)                                # tabular, not images
    with pytest.raises(ValueError):
        cutmix(np.zeros((3, 4, 4, 3, 2)), [0, 1, 2])  # 5-D
    with pytest.raises(ValueError):
        cutmix(images, labels, alpha=-1)
    with pytest.raises(ValueError):
        cutmix(images, [0, 1])                      # label mismatch
