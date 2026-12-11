import numpy as np
import pytest

from mixup_augment.mixup_augment import (
    mixup_batch,
    mixup_cross_entropy,
    mixup_pair,
    sample_lambda,
)
from mixup_augment.demo import make_shapes


def test_lambda_one_returns_first_image_and_label():
    square, circle = make_shapes()
    mixed, label, lam = mixup_pair(square, circle, [1.0, 0.0], [0.0, 1.0],
                                   lam=1.0)
    assert lam == 1.0
    assert mixed == pytest.approx(square)
    assert label == pytest.approx([1.0, 0.0])


def test_lambda_zero_returns_second():
    square, circle = make_shapes()
    mixed, label, _ = mixup_pair(square, circle, 0.0, 1.0, lam=0.0)
    assert mixed == pytest.approx(circle)
    assert label == pytest.approx(1.0)


def test_lambda_half_is_average_and_label_sums_to_one():
    square, circle = make_shapes()
    mixed, label, _ = mixup_pair(square, circle, [1.0, 0.0], [0.0, 1.0],
                                 lam=0.5)
    assert mixed == pytest.approx((square + circle) / 2)
    assert label == pytest.approx([0.5, 0.5])
    assert label.sum() == pytest.approx(1.0)


def test_sampled_lambda_in_unit_interval():
    for seed in range(20):
        assert 0.0 <= sample_lambda(0.2, seed=seed) <= 1.0


def test_large_alpha_lambda_concentrates_near_half():
    samples = [sample_lambda(50.0, seed=s) for s in range(50)]
    assert np.mean(samples) == pytest.approx(0.5, abs=0.05)
    assert np.std(samples) < 0.1


def test_small_alpha_lambda_near_edges():
    samples = np.array([sample_lambda(0.05, seed=s) for s in range(50)])
    assert np.mean(np.minimum(samples, 1 - samples)) < 0.1


def test_deterministic_with_seed():
    square, circle = make_shapes()
    first = mixup_pair(square, circle, 0, 1, alpha=0.2, seed=7)
    second = mixup_pair(square, circle, 0, 1, alpha=0.2, seed=7)
    assert first[2] == second[2]
    assert np.array_equal(first[0], second[0])


def test_batch_mixing_shapes_and_labels():
    rng = np.random.default_rng(0)
    images = rng.uniform(0, 1, (6, 16, 16, 3))
    labels = np.arange(6)
    mixed, labels_a, labels_b, lam = mixup_batch(images, labels, seed=0)
    assert mixed.shape == images.shape
    assert np.array_equal(labels_a, labels)
    assert sorted(labels_b.tolist()) == list(range(6))  # a permutation
    assert 0.0 <= lam <= 1.0


def test_batch_lambda_one_is_identity():
    images = np.random.default_rng(0).uniform(0, 1, (4, 8, 8))
    mixed, _, _, _ = mixup_batch(images, np.arange(4), lam=1.0, seed=0)
    assert mixed == pytest.approx(images)


def test_mixed_pixel_values_within_input_range():
    rng = np.random.default_rng(0)
    images = rng.uniform(0, 1, (8, 16, 16))
    mixed, _, _, _ = mixup_batch(images, np.arange(8), alpha=1.0, seed=3)
    assert mixed.min() >= 0.0 and mixed.max() <= 1.0


def test_mixup_loss_is_convex_combination():
    logits = np.array([[2.0, 0.0], [0.0, 2.0]])
    labels_a, labels_b = np.array([0, 1]), np.array([1, 0])
    loss_a = mixup_cross_entropy(logits, labels_a, labels_b, lam=1.0)
    loss_b = mixup_cross_entropy(logits, labels_a, labels_b, lam=0.0)
    loss_mid = mixup_cross_entropy(logits, labels_a, labels_b, lam=0.5)
    assert loss_mid == pytest.approx((loss_a + loss_b) / 2)
    assert loss_a < loss_b  # confident correct predictions


@pytest.mark.parametrize("alpha", [0, -1.0, np.nan])
def test_invalid_alpha_rejected(alpha):
    with pytest.raises(ValueError):
        sample_lambda(alpha)


def test_invalid_lambda_rejected():
    square, circle = make_shapes()
    with pytest.raises(ValueError):
        mixup_pair(square, circle, 0, 1, lam=1.5)


def test_shape_mismatches_rejected():
    with pytest.raises(ValueError):
        mixup_pair(np.zeros((8, 8)), np.zeros((9, 9)), 0, 1, lam=0.5)
    with pytest.raises(ValueError):
        mixup_batch(np.zeros((4, 8, 8)), np.arange(3), seed=0)
    with pytest.raises(ValueError):
        mixup_batch(np.zeros((1, 8, 8)), np.arange(1), seed=0)


def test_invalid_loss_labels_rejected():
    with pytest.raises(ValueError):
        mixup_cross_entropy(np.zeros((2, 3)), np.array([0, 5]),
                            np.array([0, 1]), lam=0.5)
