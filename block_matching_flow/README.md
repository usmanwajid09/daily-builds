# block_matching_flow

Block-matching optical flow. For each non-overlapping block of the
first frame, an exhaustive search over a square window in the second
frame finds the displacement with the lowest sum of absolute
differences (SAD). Blocks whose best match is still poor (mean
absolute difference above `max_mean_abs_diff`) are flagged occluded —
something appeared, disappeared, or moved out of frame — and get a
zero flow vector instead of an unreliable one.

## Run

```bash
python block_matching_flow/demo.py
python -m pytest tests/test_block_matching_flow.py -q
```

## Example output

```text
true shift: (dy=3, dx=2)
recovered mean flow: (dy=2.27, dx=1.64)
recovered mean flow, interior blocks: (dy=3.00, dx=2.00)
median flow: (dy=3, dx=2)
mean best-match MAD: 6.801 grey levels
occluded blocks: 0 / 80
identical frames -> mean flow: (0.0, 0.0)
occluded blocks with blacked-out patch: 24 / 80
fully blacked-out blocks flagged occluded: 4 / 4
(border blocks are also flagged: their content shifted out of frame)
```

The (3, 2) pixel shift is recovered exactly by the median and by the
mean over interior blocks; the overall mean is pulled off by border
blocks whose content shifted out of frame. All 4 blocks of a blacked-out
patch are flagged occluded, and identical frames give zero flow.

## API

- `block_matching_flow(frame1, frame2, block_size=8, search_radius=7, max_mean_abs_diff=40.0)` — returns `(flow_y, flow_x, mean_abs_diff, occluded)`.
- `mean_flow(flow_y, flow_x, occluded=None)` — mean `(dy, dx)` over non-occluded blocks.

Only NumPy and the standard library are used.
