"""Tests for paq_context_mixer."""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from paq_context_mixer.paq_context_mixer import (
    ContextMixer, evaluate, squash, stretch)

TEXT = (b"the quick brown fox jumps over the lazy dog. "
        b"pack my box with five dozen liquor jugs. ") * 40


def test_prediction_in_open_unit_interval():
    mixer = ContextMixer()
    for byte in b"hello world, hello PAQ":
        for shift in range(7, -1, -1):
            p = mixer.predict_bit()
            assert 0.0 < p < 1.0
            mixer.update((byte >> shift) & 1)


def test_initial_prediction_is_half():
    assert ContextMixer().predict_bit() == pytest.approx(0.5)


def test_predict_is_idempotent_without_update():
    mixer = ContextMixer()
    mixer.process(b"some training text")
    assert mixer.predict_bit() == mixer.predict_bit()


def test_learns_constant_bits():
    mixer = ContextMixer()
    stats = mixer.process(b"\xff" * 200)
    assert stats["bits_per_byte"] < 1.0
    assert mixer.predict_bit() > 0.9


def test_mixer_beats_order0_on_text():
    result = evaluate(TEXT)
    assert result["mixer_bits_per_byte"] < result["order0_bits_per_byte"]
    assert result["saving_bits_per_byte"] > 0.5
    assert result["bytes"] == len(TEXT)


def test_higher_orders_gain_weight_on_text():
    result = evaluate(TEXT)
    weights = result["weights"]
    assert len(weights) == 3
    assert weights[1] > 0 and weights[2] > 0


def test_model_predictions_shape_and_range():
    mixer = ContextMixer()
    mixer.process(b"abababab" * 20)
    predictions = mixer.model_predictions()
    assert len(predictions) == 3
    assert all(0.0 < p < 1.0 for p in predictions)


def test_process_stats():
    mixer = ContextMixer()
    stats = mixer.process(b"hello")
    assert stats["bytes"] == 5
    assert stats["bits"] == pytest.approx(stats["bits_per_byte"] * 5)
    assert mixer.bits_seen == 40


def test_reset_forgets():
    mixer = ContextMixer()
    mixer.process(b"\xff" * 100)
    mixer.reset()
    assert mixer.predict_bit() == pytest.approx(0.5)
    assert mixer.bits_seen == 0
    assert mixer.weights == [1.0, 1.0, 1.0]


def test_custom_orders():
    mixer = ContextMixer(orders=(0,))
    stats = mixer.process(TEXT)
    assert stats["bits_per_byte"] > evaluate(TEXT)["mixer_bits_per_byte"]


def test_stretch_squash_inverse():
    for p in (0.01, 0.25, 0.5, 0.9, 0.99):
        assert squash(stretch(p)) == pytest.approx(p, abs=1e-6)
    assert stretch(0.5) == pytest.approx(0.0)
    assert squash(0.0) == pytest.approx(0.5)
    assert 0.0 < squash(-1000) < 1.0
    assert 0.0 < squash(1000) < 1.0


def test_log_loss_accounting():
    mixer = ContextMixer()
    mixer.predict_bit()
    mixer.update(1)
    # First prediction is 0.5, so exactly 1 bit of log loss.
    assert mixer.total_log_loss == pytest.approx(1.0)
    assert mixer.bits_seen == 1


def test_invalid_learning_rate_and_orders():
    with pytest.raises(ValueError):
        ContextMixer(learning_rate=0)
    with pytest.raises(ValueError):
        ContextMixer(learning_rate=1.5)
    with pytest.raises(TypeError):
        ContextMixer(learning_rate="fast")
    with pytest.raises(ValueError):
        ContextMixer(orders=())
    with pytest.raises(ValueError):
        ContextMixer(orders=(0, 0))
    with pytest.raises(ValueError):
        ContextMixer(orders=(-1,))


def test_invalid_bits_and_data():
    mixer = ContextMixer()
    with pytest.raises(ValueError):
        mixer.update(2)
    with pytest.raises(TypeError):
        mixer.update(True)
    with pytest.raises(TypeError):
        mixer.update(0.5)
    with pytest.raises(ValueError):
        mixer.process(b"")
    with pytest.raises(TypeError):
        mixer.process("text")
    with pytest.raises(ValueError):
        evaluate(b"")


def test_stretch_validation():
    with pytest.raises(ValueError):
        stretch(-0.1)
    with pytest.raises(ValueError):
        stretch(1.1)
    with pytest.raises(TypeError):
        stretch("0.5")
    assert math.isfinite(stretch(0.0)) and math.isfinite(stretch(1.0))
