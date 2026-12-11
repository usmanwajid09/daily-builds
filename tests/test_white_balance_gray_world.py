import numpy as np
import pytest

from white_balance_gray_world.white_balance_gray_world import (
    apply_gains,
    channel_means,
    colour_cast,
    estimate_illuminant,
    gray_world_gains,
    white_balance,
    white_patch_gains,
)
from white_balance_gray_world.demo import make_cast_image


def test_gray_world_equalises_channel_means():
    balanced, _ = white_balance(make_cast_image(), method="gray_world")
    means = channel_means(balanced)
    assert means == pytest.approx(np.full(3, means.mean()), rel=1e-9)


def test_cast_reduced_to_near_zero():
    image = make_cast_image()
    balanced, _ = white_balance(image)
    assert colour_cast(image) > 0.2
    assert colour_cast(balanced) < 1e-9


def test_gains_inverse_of_illuminant():
    # Warm illuminant (1.4, 1.0, 0.6): blue needs the biggest gain.
    gains = gray_world_gains(make_cast_image(illuminant=(1.4, 1.0, 0.6)))
    assert gains[2] > gains[1] > gains[0]
    assert gains * np.array([1.4, 1.0, 0.6]) == pytest.approx(
        np.full(3, gains[1]), rel=1e-9)


def test_neutral_image_gains_are_one():
    rng = np.random.default_rng(0)
    gray = rng.uniform(0, 255, (32, 32, 1)) * np.ones(3)
    assert gray_world_gains(gray) == pytest.approx(np.ones(3))


def test_white_patch_equalises_bright_percentile():
    image = make_cast_image()
    balanced, _ = white_balance(image, method="white_patch", percentile=99)
    reference = np.percentile(balanced.reshape(-1, 3), 99, axis=0)
    assert reference == pytest.approx(np.full(3, reference.mean()), rel=1e-9)


def test_white_patch_recovers_white_object():
    image = np.full((20, 20, 3), 50.0) * np.array([1.4, 1.0, 0.6])
    image[:5, :5] = np.array([200.0, 200.0, 200.0]) * [1.4, 1.0, 0.6]
    balanced, _ = white_balance(image, method="white_patch", percentile=100)
    white = balanced[0, 0]
    assert white == pytest.approx(np.full(3, white.mean()), rel=1e-9)


def test_estimate_illuminant_direction():
    illuminant = estimate_illuminant(make_cast_image(
        illuminant=(1.4, 1.0, 0.6)))
    assert illuminant == pytest.approx([1.4, 1.0, 0.6], rel=1e-9)


def test_apply_gains_and_clipping():
    image = np.full((4, 4, 3), 200.0)
    result = apply_gains(image, [2.0, 1.0, 0.5], clip_max=255.0)
    assert result[0, 0] == pytest.approx([255.0, 200.0, 100.0])


def test_colour_cast_of_neutral_is_zero():
    assert colour_cast(np.full((8, 8, 3), 128.0)) == pytest.approx(0.0)


def test_target_mean_preserved_by_default():
    image = make_cast_image()
    balanced, _ = white_balance(image)
    assert channel_means(balanced).mean() == pytest.approx(
        channel_means(image).mean())


@pytest.mark.parametrize("bad", [np.zeros((16, 16)), np.zeros((16, 16, 4)),
                                 np.full((8, 8, 3), -1.0),
                                 np.full((8, 8, 3), np.inf)])
def test_invalid_image_rejected(bad):
    with pytest.raises(ValueError):
        white_balance(bad)


def test_black_image_rejected():
    with pytest.raises(ValueError):
        gray_world_gains(np.zeros((8, 8, 3)))


def test_unknown_method_rejected():
    with pytest.raises(ValueError):
        white_balance(make_cast_image(), method="shades_of_gray")


def test_invalid_percentile_rejected():
    with pytest.raises(ValueError):
        white_patch_gains(make_cast_image(), percentile=0)
    with pytest.raises(ValueError):
        white_patch_gains(make_cast_image(), percentile=101)


def test_invalid_gains_rejected():
    with pytest.raises(ValueError):
        apply_gains(make_cast_image(), [1.0, 0.0, 1.0])
    with pytest.raises(ValueError):
        apply_gains(make_cast_image(), [1.0, 1.0])
