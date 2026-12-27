# flood_fill_region

Flood fill / fixed-range region growing with a colour tolerance and
4- or 8-connectivity, from scratch (BFS) with numpy.

Images are float arrays in `[0, 1]`, grayscale `(H, W)` or colour
`(H, W, 3)` (uint8 converted by /255). A pixel joins when every channel
is within `tolerance` of the seed pixel.

## Run
```bash
cd ~/workspace/daily-builds
~/workspace/db-venv/bin/python -m flood_fill_region.demo
~/workspace/db-venv/bin/python -m pytest tests/test_flood_fill_region.py -q
```

## API
- `flood_fill(image, seed, tolerance=0.1, connectivity=4)` -> boolean mask
- `region_stats(image, mask)` -> dict (area, mean_color, bbox, centroid)
- `flood_fill_region(image, seed, ...)` -> mask plus stats in one dict
