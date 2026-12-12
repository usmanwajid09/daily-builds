import numpy as np
import pytest
from kaze_features.kaze_features import (SimplifiedKAZE, compute_descriptors,
                                         detect_keypoints, hessian_response,
                                         nonlinear_scale_space,
                                         perona_malik_diffusion)


def blob_image():
    img = np.full((60, 60), 20.0)
    yy, xx = np.mgrid[0:60, 0:60]
    img[(yy - 30) ** 2 + (xx - 30) ** 2 <= 64] = 230.0
    return img


def test_diffusion_smooths_noise():
    rng = np.random.default_rng(0)
    noisy = 100 + rng.normal(0, 20, (40, 40))
    out = perona_malik_diffusion(noisy, iterations=20, kappa=30)
    assert out.std() < noisy.std()


def test_diffusion_preserves_step_edge_better_than_flat():
    img = np.zeros((30, 30)); img[:, 15:] = 200.0
    out = perona_malik_diffusion(img, iterations=20, kappa=30)
    # Edge jump stays sharp: columns just either side keep most contrast.
    assert out[15, 16] - out[15, 13] > 150


def test_diffusion_zero_iterations_identity():
    img = blob_image()
    assert np.array_equal(perona_malik_diffusion(img, iterations=0), img)


def test_diffusion_validation():
    with pytest.raises(ValueError):
        perona_malik_diffusion(np.zeros((10, 10)), gamma=0.5)
    with pytest.raises(ValueError):
        perona_malik_diffusion(np.zeros((10, 10)), kappa=0)
    with pytest.raises(ValueError):
        perona_malik_diffusion(np.zeros((10, 10, 3)))


def test_scale_space_levels():
    levels = nonlinear_scale_space(blob_image(), n_levels=4)
    assert len(levels) == 4
    assert all(l.shape == (60, 60) for l in levels)
    # Later levels are smoother (lower gradient energy).
    energy = [np.abs(np.gradient(l)).mean() for l in levels]
    assert energy[-1] < energy[0]


def test_hessian_response_blob_centre_positive():
    yy, xx = np.mgrid[0:60, 0:60]
    smooth_blob = 230 * np.exp(-((yy - 30) ** 2 + (xx - 30) ** 2) / 50.0)
    resp = hessian_response(smooth_blob)
    assert resp.shape == (60, 60)
    assert resp[30, 30] > 0  # bright blob: Lxx, Lyy both negative
    assert resp[30, 30] == resp.max()


def test_hessian_flat_image_zero():
    assert np.allclose(hessian_response(np.full((20, 20), 7.0)), 0)


def test_detect_finds_blob_region():
    coords, responses, scales = detect_keypoints(blob_image())
    assert len(coords) >= 1
    dist = np.hypot(coords[:, 0] - 30, coords[:, 1] - 30)
    assert dist.min() <= 10
    assert np.all(responses > 0)
    assert np.all((scales >= 0) & (scales < 4))


def test_detect_flat_image_no_keypoints():
    coords, responses, scales = detect_keypoints(np.full((40, 40), 100.0))
    assert len(coords) == 0 and len(responses) == 0


def test_detect_respects_max_keypoints():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 255, (80, 80)).astype(float)
    coords, _, _ = detect_keypoints(img, max_keypoints=10)
    assert len(coords) <= 10


def test_detect_validation():
    with pytest.raises(ValueError):
        detect_keypoints(blob_image(), threshold_ratio=1.5)
    with pytest.raises(ValueError):
        detect_keypoints(np.zeros((3, 3)))


def test_descriptors_shape_and_norm():
    img = blob_image()
    coords, _, _ = detect_keypoints(img)
    desc = compute_descriptors(img, coords)
    assert desc.shape == (len(coords), 128)
    norms = np.linalg.norm(desc, axis=1)
    assert np.allclose(norms[norms > 0], 1.0, atol=1e-6)


def test_descriptors_empty_and_validation():
    img = blob_image()
    assert compute_descriptors(img, np.empty((0, 2), dtype=int)).shape == (0, 128)
    with pytest.raises(ValueError):
        compute_descriptors(img, np.array([[100, 0]]))
    with pytest.raises(ValueError):
        compute_descriptors(img, np.array([[5, 5]]), patch_size=15)


def test_class_detect_and_compute():
    result = SimplifiedKAZE(max_keypoints=20).detect_and_compute(blob_image())
    assert set(result) == {"coords", "responses", "scales", "descriptors"}
    assert result["descriptors"].shape[0] == len(result["coords"])
    # Responses sorted strongest first.
    assert np.all(np.diff(result["responses"]) <= 0)


def test_nonfinite_rejected():
    img = blob_image(); img[0, 0] = np.nan
    with pytest.raises(ValueError):
        detect_keypoints(img)
