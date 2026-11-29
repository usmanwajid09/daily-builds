"""Tests for block_matching_flow."""
import numpy as np
import pytest

from block_matching_flow.flow import block_matching_flow, mean_flow


def make_frame(seed=11):
    rng = np.random.default_rng(seed)
    frame = rng.uniform(0, 255, (64, 80))
    return 0.25 * (
        frame
        + np.roll(frame, 1, axis=0)
        + np.roll(frame, 1, axis=1)
        + np.roll(frame, (1, 1), axis=(0, 1))
    )


def shift_frame(frame, dy, dx):
    out = np.zeros_like(frame)
    r0, r1 = max(0, dy), min(frame.shape[0], frame.shape[0] + dy)
    c0, c1 = max(0, dx), min(frame.shape[1], frame.shape[1] + dx)
    s0, s1 = max(0, -dy), min(frame.shape[0], frame.shape[0] - dy)
    t0, t1 = max(0, -dx), min(frame.shape[1], frame.shape[1] - dx)
    out[r0:r1, c0:c1] = frame[s0:s1, t0:t1]
    return out


def test_identical_frames_give_zero_flow():
    frame = make_frame()
    fy, fx, mad, occ = block_matching_flow(frame, frame)
    assert np.all(fy == 0) and np.all(fx == 0)
    assert np.all(mad == 0)
    assert not occ.any()


def test_known_shift_recovered_by_median():
    frame1 = make_frame()
    frame2 = shift_frame(frame1, 3, 2)
    fy, fx, _, _ = block_matching_flow(frame1, frame2, block_size=8, search_radius=7)
    assert np.median(fy) == 3
    assert np.median(fx) == 2


def test_known_shift_recovered_interior_mean():
    frame1 = make_frame()
    frame2 = shift_frame(frame1, 3, 2)
    fy, fx, _, _ = block_matching_flow(frame1, frame2, block_size=8, search_radius=7)
    assert float(np.mean(fy[1:-1, 1:-1])) == pytest.approx(3.0)
    assert float(np.mean(fx[1:-1, 1:-1])) == pytest.approx(2.0)


def test_negative_shift_recovered():
    frame1 = make_frame()
    frame2 = shift_frame(frame1, -2, -4)
    fy, fx, _, _ = block_matching_flow(frame1, frame2, block_size=8, search_radius=7)
    assert np.median(fy) == -2
    assert np.median(fx) == -4


def test_output_shapes():
    frame = make_frame()
    fy, fx, mad, occ = block_matching_flow(frame, frame, block_size=8)
    assert fy.shape == (8, 10)
    assert fx.shape == (8, 10)
    assert mad.shape == (8, 10)
    assert occ.shape == (8, 10)


def test_flow_within_search_radius():
    frame1 = make_frame()
    frame2 = shift_frame(frame1, 3, 2)
    fy, fx, _, _ = block_matching_flow(frame1, frame2, block_size=8, search_radius=5)
    assert np.all(np.abs(fy) <= 5) and np.all(np.abs(fx) <= 5)


def test_blacked_out_patch_flagged_occluded():
    frame1 = make_frame()
    frame2 = shift_frame(frame1, 3, 2)
    frame2[24:40, 32:48] = 0.0
    _, _, _, occ = block_matching_flow(
        frame1, frame2, block_size=8, search_radius=7, max_mean_abs_diff=25.0
    )
    for br, bc in [(3, 4), (3, 5), (4, 4), (4, 5)]:
        assert occ[br, bc]


def test_no_occlusion_on_clean_shift():
    frame1 = make_frame()
    frame2 = shift_frame(frame1, 3, 2)
    _, _, _, occ = block_matching_flow(frame1, frame2, block_size=8, search_radius=7)
    assert occ[1:-1, 1:-1].sum() == 0


def test_mean_flow_ignores_occluded_blocks():
    fy = np.array([[3, 3], [0, 3]])
    fx = np.array([[2, 2], [0, 2]])
    occ = np.array([[False, False], [True, False]])
    assert mean_flow(fy, fx, occ) == (3.0, 2.0)


def test_mean_flow_all_occluded_raises():
    with pytest.raises(ValueError):
        mean_flow(np.zeros((2, 2)), np.zeros((2, 2)), np.ones((2, 2), dtype=bool))


def test_mismatched_shapes_raise():
    with pytest.raises(ValueError):
        block_matching_flow(np.zeros((16, 16)), np.zeros((16, 24)))


def test_1d_frame_raises():
    with pytest.raises(ValueError):
        block_matching_flow(np.zeros(16), np.zeros(16))


def test_zero_block_size_raises():
    with pytest.raises(ValueError):
        block_matching_flow(np.zeros((16, 16)), np.zeros((16, 16)), block_size=0)


def test_negative_search_radius_raises():
    with pytest.raises(ValueError):
        block_matching_flow(
            np.zeros((16, 16)), np.zeros((16, 16)), search_radius=-1
        )


def test_block_larger_than_frame_raises():
    with pytest.raises(ValueError):
        block_matching_flow(np.zeros((8, 8)), np.zeros((8, 8)), block_size=16)


def test_negative_occlusion_threshold_raises():
    with pytest.raises(ValueError):
        block_matching_flow(
            np.zeros((16, 16)), np.zeros((16, 16)), max_mean_abs_diff=-1
        )
