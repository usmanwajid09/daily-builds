# kirsch_edge_detector

Kirsch compass edge operator: eight directional 3×3 kernels that
detect edges and report their orientation.

## What it does

- `kirsch_edges(img)` — returns `(magnitude, direction)`: the maximum
  absolute response over the 8 kernels, and the index (0–7) of the
  kernel that produced it, i.e. N, NE, E, SE, S, SW, W, NW.
- `convolve_3x3(img, kernel)` — 3×3 correlation with edge-replicated
  padding.
- `KIRSCH_KERNELS` — the 8 kernels; each sums to zero, so a uniform
  image gives exactly zero response.

## How it works

Each Kirsch kernel is a 3×3 mask with +5 on one side and −3 elsewhere,
rotated in 45° steps. Convolving with all eight and keeping the
largest absolute response finds the strongest edge at each pixel and
which compass direction it runs in.

## Run

```bash
python kirsch_edge_detector/demo.py
python -m pytest tests/test_kirsch_edge_detector.py -q
```

## Example output

```
Scene: 60x60 disc (r=10) + rectangle
Max Kirsch magnitude: 3825
Edge pixels above 25% of max: 312 (8.67% of image)
Disc ring pixels detected as edges: 128/128
Edge directions present: N:99, NE:18, E:63, SE:10, S:65, SW:10, W:43, NW:4
Uniform image max magnitude: 0.0
```
