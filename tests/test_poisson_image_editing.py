import numpy as np
import pytest
from poisson_image_editing.poisson_image_editing import (poisson_solve,
                                                         seamless_clone)


def disc_setup():
    target = np.tile(np.linspace(40, 160, 60), (50, 1))
    source = np.full((30, 30), 200.0)
    yy, xx = np.mgrid[0:30, 0:30]
    mask = (yy - 15) ** 2 + (xx - 15) ** 2 <= 100
    source[mask] = 200 + 30 * np.sin(xx[mask] / 3.0)
    return source, target, mask


def test_outside_mask_unchanged():
    source, target, mask = disc_setup()
    out = seamless_clone(source, target, mask, offset=(10, 10), tol=1e-5)
    placed = np.zeros_like(target, dtype=bool)
    placed[10:40, 10:40] = mask
    assert np.array_equal(out[~placed], target[~placed])
    assert not np.allclose(out[placed], target[placed])


def test_boundary_seam_smaller_than_naive():
    source, target, mask = disc_setup()
    out = seamless_clone(source, target, mask, offset=(10, 10), tol=1e-6)
    naive = target.copy()
    naive[10:40, 10:40][mask] = source[mask]
    placed = np.zeros_like(target, dtype=bool)
    placed[10:40, 10:40] = mask
    boundary = placed & ~np.roll(placed, 1, axis=0)
    jump = lambda img: np.abs(img[boundary]
                              - np.roll(img, 1, axis=0)[boundary]).mean()
    assert jump(out) < jump(naive) * 0.5


def test_source_gradients_preserved():
    # Constant-offset source: solution should equal source + constant shift
    # determined by the boundary (here target is flat 100, source flat 200
    # with a bump -> interior keeps the bump shape).
    target = np.full((40, 40), 100.0)
    source = np.full((40, 40), 200.0)
    source[18:22, 18:22] = 260.0
    mask = np.zeros((40, 40), dtype=bool)
    mask[10:30, 10:30] = True
    out, info = seamless_clone(source, target, mask, tol=1e-7,
                               return_info=True)
    assert info["masked_pixels"] == 400
    # Bump survives: centre brighter than surrounding cloned area.
    assert out[20, 20] > out[12, 12] + 20
    # Near-boundary values pulled toward the target's 100.
    assert out[10, 20] < 160


def test_identical_source_target_is_identity():
    rng = np.random.default_rng(0)
    img = rng.uniform(0, 255, (30, 30))
    mask = np.zeros((30, 30), dtype=bool)
    mask[5:25, 5:25] = True
    out = seamless_clone(img, img.copy(), mask, tol=1e-8)
    assert np.allclose(out, img, atol=1e-4)


def test_jacobi_and_gauss_seidel_agree():
    source, target, mask = disc_setup()
    a = seamless_clone(source, target, mask, offset=(10, 10), tol=1e-7,
                       method="jacobi", max_iterations=5000)
    b = seamless_clone(source, target, mask, offset=(10, 10), tol=1e-7,
                       method="gauss-seidel", max_iterations=5000)
    assert np.allclose(a, b, atol=1e-3)


def test_gauss_seidel_converges_faster():
    source, target, mask = disc_setup()
    _, info_j = seamless_clone(source, target, mask, offset=(10, 10),
                               tol=1e-5, method="jacobi", return_info=True)
    _, info_g = seamless_clone(source, target, mask, offset=(10, 10),
                               tol=1e-5, method="gauss-seidel",
                               return_info=True)
    assert info_g["iterations"] < info_j["iterations"]


def test_colour_and_uint8():
    source, target, mask = disc_setup()
    src3 = np.stack([source] * 3, axis=-1).astype(np.uint8)
    tgt3 = np.stack([target] * 3, axis=-1).astype(np.uint8)
    out = seamless_clone(src3, tgt3, mask, offset=(5, 5), tol=1e-4)
    assert out.shape == tgt3.shape and out.dtype == np.uint8
    assert np.allclose(out[..., 0], out[..., 1], atol=1)


def test_negative_offset_crops():
    source, target, mask = disc_setup()
    out = seamless_clone(source, target, mask, offset=(-10, -10), tol=1e-5)
    assert out.shape == target.shape


def test_poisson_solve_empty_mask():
    img = np.ones((10, 10)) * 5
    out, iters, change = poisson_solve(img, img, np.zeros((10, 10), bool))
    assert np.array_equal(out, img) and iters == 0


def test_validation():
    source, target, mask = disc_setup()
    with pytest.raises(ValueError):
        seamless_clone(source, target, mask[:10])          # mask mismatch
    with pytest.raises(ValueError):
        seamless_clone(source, target, mask, offset=(1000, 0))  # outside
    with pytest.raises(ValueError):
        seamless_clone(source, target, np.zeros_like(mask))     # empty mask
    with pytest.raises(ValueError):
        seamless_clone(source, target, mask, method="sor")
    with pytest.raises(ValueError):
        seamless_clone(np.stack([source] * 3, -1), target, mask)  # gray/colour
    with pytest.raises(ValueError):
        poisson_solve(source, target, mask)  # different sizes


def test_convergence_info_reported():
    source, target, mask = disc_setup()
    _, info = seamless_clone(source, target, mask, offset=(10, 10),
                             tol=1e-5, return_info=True)
    assert info["iterations"] > 1
    assert info["final_change"] < 1e-5
    assert info["masked_pixels"] == int(mask.sum())


def test_max_iterations_caps_solver():
    source, target, mask = disc_setup()
    _, iters, change = poisson_solve(
        np.pad(source, ((10, 10), (15, 15)))[:50, :60], target,
        np.pad(mask, ((10, 10), (15, 15)))[:50, :60],
        max_iterations=3, tol=1e-12)
    assert iters == 3 and change > 1e-12
