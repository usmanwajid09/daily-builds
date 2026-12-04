import numpy as np
import pytest

from exposure_fusion import (
    combined_weights,
    contrast_weight,
    exposure_fusion,
    exposure_weight,
    gaussian_pyramid,
    laplacian_pyramid,
    reconstruct_laplacian_pyramid,
    saturation_weight,
)
from exposure_fusion.demo import make_exposures, make_scene


def _grey_scene(height=32, width=48, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((height, width))


def _rgb_scene(height=32, width=48, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((height, width, 3))


def _bracket(scene, factors=(0.35, 1.0, 2.2)):
    return [np.clip(scene * f, 0.0, 1.0) for f in factors]


# --- identical exposures ---------------------------------------------------


def test_identical_exposures_fuse_to_input():
    scene = _rgb_scene()
    fused = exposure_fusion([scene, scene, scene])
    assert np.allclose(fused, scene, atol=1e-6)


def test_identical_grey_exposures_fuse_to_input():
    scene = _grey_scene()
    fused = exposure_fusion([scene, scene])
    assert np.allclose(fused, scene, atol=1e-6)


# --- output shape and range ------------------------------------------------


def test_output_shape_and_range_rgb():
    scene = _rgb_scene()
    fused = exposure_fusion(_bracket(scene))
    assert fused.shape == scene.shape
    assert fused.min() >= 0.0 and fused.max() <= 1.0


def test_output_shape_and_range_grey_odd_size():
    scene = _grey_scene(height=31, width=47)
    fused = exposure_fusion(_bracket(scene), levels=4)
    assert fused.shape == scene.shape
    assert fused.min() >= 0.0 and fused.max() <= 1.0


# --- weights ---------------------------------------------------------------


def test_weights_sum_to_one_across_exposures():
    weights = combined_weights(_bracket(_rgb_scene()))
    total = sum(weights)
    assert np.allclose(total, 1.0, atol=1e-12)
    assert all(w.shape == (32, 48) for w in weights)
    assert all(np.all(w >= 0.0) for w in weights)


def test_weight_functions_behave():
    grey = _grey_scene()
    assert saturation_weight(grey).shape == grey.shape
    assert np.allclose(saturation_weight(grey), 1.0)  # grey has no colour
    rgb = _rgb_scene()
    sat = saturation_weight(rgb)
    assert sat.shape == rgb.shape[:2]
    assert np.all(sat >= 0.0)
    # Contrast is zero on a flat image, positive on a step.
    assert np.allclose(contrast_weight(np.full((8, 8), 0.5)), 0.0)
    step = np.zeros((8, 8))
    step[:, 4:] = 1.0
    assert contrast_weight(step).max() > 0.0
    # Exposure weight peaks at mid-grey and falls off at the extremes.
    mid = exposure_weight(np.full((4, 4), 0.5))
    dark = exposure_weight(np.full((4, 4), 0.0))
    assert np.allclose(mid, 1.0)
    assert dark.max() < 0.05


# --- pyramids --------------------------------------------------------------


def test_pyramid_reconstructs_original():
    image = _grey_scene()
    pyramid = laplacian_pyramid(image, levels=4)
    assert len(pyramid) == 4
    assert len(gaussian_pyramid(image, levels=4)) == 4
    assert np.allclose(reconstruct_laplacian_pyramid(pyramid), image, atol=1e-9)


def test_pyramid_reconstructs_odd_size():
    image = _grey_scene(height=31, width=47)
    pyramid = laplacian_pyramid(image, levels=4)
    assert np.allclose(reconstruct_laplacian_pyramid(pyramid), image, atol=1e-9)


# --- blending behaviour ----------------------------------------------------


def test_two_exposures_blend_dark_region_brighter():
    scene = make_scene()
    exposures = make_exposures(scene)
    fused = exposure_fusion(exposures[:2])  # underexposed + normal only
    dark = slice(40, 56), slice(40, 56)
    fused_dark = fused.mean(axis=2)[dark].mean()
    under_dark = exposures[0].mean(axis=2)[dark].mean()
    assert fused_dark > under_dark


def test_fused_keeps_both_extremes():
    scene = make_scene()
    exposures = make_exposures(scene)
    fused = exposure_fusion(exposures).mean(axis=2)
    bright_fused = fused[:16, :].mean()
    bright_over = exposures[2].mean(axis=2)[:16, :].mean()
    dark_fused = fused[40:56, 40:56].mean()
    dark_under = exposures[0].mean(axis=2)[40:56, 40:56].mean()
    assert bright_fused < bright_over   # highlights not blown out
    assert dark_fused > dark_under      # shadows lifted


# --- invalid inputs --------------------------------------------------------


def test_single_image_raises():
    with pytest.raises(ValueError, match="at least 2"):
        exposure_fusion([_grey_scene()])


def test_mismatched_shapes_raise():
    with pytest.raises(ValueError, match="same shape"):
        exposure_fusion([_grey_scene(), _grey_scene(height=16, width=16)])


def test_out_of_range_values_raise():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        exposure_fusion([_grey_scene() * 255, _grey_scene()])


def test_nan_values_raise():
    bad = _grey_scene()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        exposure_fusion([bad, _grey_scene()])


def test_levels_below_one_raises():
    with pytest.raises(ValueError, match="levels"):
        exposure_fusion(_bracket(_grey_scene()), levels=0)


def test_bad_weights_raise():
    with pytest.raises(ValueError):
        combined_weights(_bracket(_grey_scene()), wc=0.0)
    with pytest.raises(ValueError):
        exposure_weight(_grey_scene(), sigma=-0.1)


# --- determinism -----------------------------------------------------------


def test_deterministic():
    exposures = _bracket(_rgb_scene(seed=7))
    first = exposure_fusion(exposures)
    second = exposure_fusion(exposures)
    assert np.array_equal(first, second)
