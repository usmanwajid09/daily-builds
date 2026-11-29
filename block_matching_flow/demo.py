"""Demo: block-matching optical flow on synthetic shifted frames.

Builds a random-texture frame, shifts it by (dy=3, dx=2) to make the
second frame, and recovers the shift with block matching.  A second
test blacks out a patch of frame 2, which the occlusion check should
flag instead of reporting a bogus flow vector.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from block_matching_flow.flow import block_matching_flow, mean_flow

SHIFT_Y, SHIFT_X = 3, 2


def make_frame():
    """64x80 random texture, smoothed so blocks are matchable but unique."""
    rng = np.random.default_rng(11)
    frame = rng.uniform(0, 255, (64, 80))
    frame = 0.25 * (
        frame
        + np.roll(frame, 1, axis=0)
        + np.roll(frame, 1, axis=1)
        + np.roll(frame, (1, 1), axis=(0, 1))
    )
    return frame


def shift_frame(frame, dy, dx):
    """Shift content by (dy, dx) with zero padding (no wrap-around)."""
    out = np.zeros_like(frame)
    r0, r1 = max(0, dy), min(frame.shape[0], frame.shape[0] + dy)
    c0, c1 = max(0, dx), min(frame.shape[1], frame.shape[1] + dx)
    s0, s1 = max(0, -dy), min(frame.shape[0], frame.shape[0] - dy)
    t0, t1 = max(0, -dx), min(frame.shape[1], frame.shape[1] - dx)
    out[r0:r1, c0:c1] = frame[s0:s1, t0:t1]
    return out


def main():
    frame1 = make_frame()
    frame2 = shift_frame(frame1, SHIFT_Y, SHIFT_X)
    flow_y, flow_x, mad, occluded = block_matching_flow(
        frame1, frame2, block_size=8, search_radius=7
    )
    dy, dx = mean_flow(flow_y, flow_x, occluded)
    interior_dy = float(np.mean(flow_y[1:-1, 1:-1]))
    interior_dx = float(np.mean(flow_x[1:-1, 1:-1]))
    print(f"true shift: (dy={SHIFT_Y}, dx={SHIFT_X})")
    print(f"recovered mean flow: (dy={dy:.2f}, dx={dx:.2f})")
    print(f"recovered mean flow, interior blocks: "
          f"(dy={interior_dy:.2f}, dx={interior_dx:.2f})")
    print(f"median flow: (dy={np.median(flow_y):.0f}, dx={np.median(flow_x):.0f})")
    print(f"mean best-match MAD: {mad.mean():.3f} grey levels")
    print(f"occluded blocks: {int(occluded.sum())} / {occluded.size}")
    identical = block_matching_flow(frame1, frame1, block_size=8, search_radius=7)
    print(f"identical frames -> mean flow: {mean_flow(identical[0], identical[1])}")
    frame2_occ = frame2.copy()
    frame2_occ[24:40, 32:48] = 0.0  # black out a 2x2 block region
    _, _, _, occ2 = block_matching_flow(
        frame1, frame2_occ, block_size=8, search_radius=7,
        max_mean_abs_diff=25.0,
    )
    print(f"occluded blocks with blacked-out patch: {int(occ2.sum())} / {occ2.size}")
    patch_blocks = {(3, 4), (3, 5), (4, 4), (4, 5)}  # fully blacked-out blocks
    flagged_patch = sum(1 for b in patch_blocks if occ2[b])
    print(f"fully blacked-out blocks flagged occluded: "
          f"{flagged_patch} / {len(patch_blocks)}")
    print("(border blocks are also flagged: their content shifted out of frame)")


if __name__ == "__main__":
    main()
