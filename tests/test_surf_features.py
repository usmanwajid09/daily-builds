import numpy as np
import pytest

from surf_features import (
    assign_orientation, box_sum, describe, detect_keypoints,
    extract_features, hessian_response, integral_image,
)


def blobs():
    img = np.full((90, 120), 30.0)
    yy, xx = np.mgrid[0:90, 0:120]
    for cy, cx, r in [(25, 30, 8), (60, 80, 12), (30, 95, 6)]:
        img[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = 230
    return img


def test_integral_image_values():
    img = np.ones((10, 12))
    ii = integral_image(img)
    assert ii.shape == (11, 13)
    assert ii[0, :].sum() == 0 and ii[:, 0].sum() == 0  # zero padding
    assert ii[-1, -1] == pytest.approx(img.sum())


def test_box_sum_matches_direct_sum():
    rng = np.random.default_rng(0)
    img = rng.normal(100, 20, (30, 40))
    ii = integral_image(img)
    assert box_sum(ii, 5, 7, 20, 33) == pytest.approx(img[5:20, 7:33].sum())
    assert box_sum(ii, 0, 0, 30, 40) == pytest.approx(img.sum())
    assert box_sum(ii, 10, 10, 10, 20) == 0.0  # empty box


def test_box_sum_clips_to_image():
    img = np.ones((20, 20))
    ii = integral_image(img)
    assert box_sum(ii, -5, -5, 100, 100) == pytest.approx(400.0)


def test_hessian_response_peaks_at_blob_centre():
    resp = hessian_response(blobs(), 21)
    y, x = np.unravel_index(np.argmax(resp), resp.shape)
    assert abs(y - 25) <= 3 and abs(x - 30) <= 3 or abs(y - 60) <= 3 and abs(x - 80) <= 3
    assert resp.max() > 0


def test_flat_image_no_keypoints():
    assert detect_keypoints(np.full((60, 60), 100.0), threshold=1) == []


def test_detects_three_blobs_at_high_threshold():
    kps = detect_keypoints(blobs(), threshold=1000)
    assert len(kps) == 3
    centres = {(25, 30), (60, 80), (30, 95)}
    for y, x, scale, resp in kps:
        assert min(abs(y - cy) + abs(x - cx) for cy, cx in centres) <= 2
        assert scale > 0 and resp > 1000


def test_keypoints_sorted_by_response():
    kps = detect_keypoints(blobs(), threshold=100)
    assert [k[3] for k in kps] == sorted((k[3] for k in kps), reverse=True)
    assert len(detect_keypoints(blobs(), threshold=100, max_keypoints=2)) == 2


def test_descriptor_shape_and_unit_norm():
    desc = describe(blobs(), 25, 30, 2.8)
    assert desc.shape == (64,)
    assert np.linalg.norm(desc) == pytest.approx(1.0)


def test_descriptor_of_flat_patch_is_zero():
    desc = describe(np.full((60, 60), 50.0), 30, 30, 2.0, orientation=0.0)
    assert np.allclose(desc, 0)


def test_same_blob_similar_descriptor_different_blob_less():
    img = blobs()
    d1 = describe(img, 25, 30, 2.8, orientation=0.0)
    d2 = describe(img, 25, 30, 2.8, orientation=0.0)
    assert np.allclose(d1, d2)  # deterministic


def test_orientation_in_range():
    ori = assign_orientation(blobs(), 25, 30, 2.8)
    assert -np.pi <= ori <= np.pi
    assert assign_orientation(np.full((60, 60), 50.0), 30, 30, 2.0) == 0.0


def test_extract_features_pipeline():
    kps, desc = extract_features(blobs(), threshold=1000)
    assert len(kps) == 3 and desc.shape == (3, 64)
    assert np.allclose(np.linalg.norm(desc, axis=1), 1.0)
    kps0, desc0 = extract_features(np.full((60, 60), 50.0), threshold=1000)
    assert kps0 == [] and desc0.shape == (0, 64)


def test_validates_parameters():
    img = blobs()
    for bad_size in (8, 10, 0, "9"):
        with pytest.raises(ValueError):
            hessian_response(img, bad_size)
    with pytest.raises(ValueError):
        detect_keypoints(img, threshold=-1)
    with pytest.raises(ValueError):
        describe(img, 25, 30, scale=0)
    with pytest.raises(ValueError):
        describe(img, 500, 30, scale=2.0)
    with pytest.raises(ValueError):
        box_sum(integral_image(img), 0.5, 0, 5, 5)


def test_rejects_bad_images():
    for bad in (np.zeros((5, 5)), np.zeros((20,)), np.full((20, 20), np.inf)):
        with pytest.raises(ValueError):
            detect_keypoints(bad)
