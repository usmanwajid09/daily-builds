"""Tests for background_model_mog."""

import numpy as np
import pytest

from background_model_mog.model import MoGBackgroundModel
from background_model_mog.demo import make_sequence


def _train(model, frames):
    masks = [model.update(f) for f in frames]
    return masks


def test_first_update_initialises_and_returns_empty_mask():
    model = MoGBackgroundModel(10, 12)
    mask = model.update(np.full((10, 12), 100.0))
    assert mask.shape == (10, 12)
    assert mask.dtype == bool
    assert not mask.any()
    assert model.initialised


def test_static_frames_have_low_foreground_rate():
    frames, _ = make_sequence(n_frames=25)
    model = MoGBackgroundModel(60, 80, match_sigma=3.0)
    masks = _train(model, frames[:20])
    rate = masks[-1].mean()
    assert rate < 0.02


def test_moving_square_detected_with_high_iou():
    frames, truths = make_sequence()
    model = MoGBackgroundModel(60, 80, match_sigma=3.0)
    masks = _train(model, frames)
    mask, truth = masks[-1], truths[-1]
    inter = int(np.logical_and(mask, truth).sum())
    union = int(np.logical_or(mask, truth).sum())
    assert inter / union > 0.8


def test_foreground_jumps_when_object_appears():
    frames, _ = make_sequence()
    model = MoGBackgroundModel(60, 80, match_sigma=3.0)
    masks = _train(model, frames)
    assert masks[19].sum() < 100
    assert masks[20].sum() > 100


def test_stopped_object_is_absorbed_into_background():
    # A square that appears and then stops moving should fade from
    # the foreground as the model adapts.
    rng = np.random.default_rng(0)
    height, width = 30, 40
    model = MoGBackgroundModel(height, width, alpha=0.2, match_sigma=3.0)
    for _ in range(10):
        model.update(rng.normal(100.0, 3.0, size=(height, width)))
    counts = []
    for _ in range(60):
        frame = rng.normal(100.0, 3.0, size=(height, width))
        frame[10:20, 10:20] = 200.0
        counts.append(int(model.update(frame).sum()))
    assert counts[0] > 80
    assert counts[-1] < 20


def test_background_mask_covers_most_gaussians_after_training():
    frames, _ = make_sequence(n_frames=20)
    model = MoGBackgroundModel(60, 80, match_sigma=3.0)
    _train(model, frames)
    is_bg = model.background_mask()
    assert is_bg.shape == (60, 80, 3)
    # At least one Gaussian per pixel is background.
    assert is_bg.any(axis=2).all()


def test_weights_sum_to_one():
    frames, _ = make_sequence(n_frames=25)
    model = MoGBackgroundModel(60, 80, match_sigma=3.0)
    _train(model, frames)
    assert np.allclose(model.weights.sum(axis=2), 1.0)


def test_wrong_frame_shape_raises():
    model = MoGBackgroundModel(10, 10)
    with pytest.raises(ValueError, match="does not match"):
        model.update(np.zeros((5, 5)))


def test_non_2d_frame_raises():
    model = MoGBackgroundModel(10, 10)
    with pytest.raises(ValueError, match="2-D"):
        model.update(np.zeros((10, 10, 3)))


def test_invalid_parameters_raise():
    with pytest.raises(ValueError, match="n_gaussians"):
        MoGBackgroundModel(10, 10, n_gaussians=0)
    with pytest.raises(ValueError, match="alpha"):
        MoGBackgroundModel(10, 10, alpha=1.0)
    with pytest.raises(ValueError, match="bg_threshold"):
        MoGBackgroundModel(10, 10, bg_threshold=0.0)
    with pytest.raises(ValueError, match="match_sigma"):
        MoGBackgroundModel(10, 10, match_sigma=0.0)


def test_foreground_fraction():
    model = MoGBackgroundModel(10, 10)
    mask = np.zeros((10, 10), dtype=bool)
    mask[:5, :] = True
    assert model.foreground_fraction(mask) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="does not match"):
        model.foreground_fraction(np.zeros((3, 3), dtype=bool))
