# distance_transform_chamfer

Two-pass chamfer distance transform of a binary image (non-zero =
foreground), approximating each foreground pixel's Euclidean distance to
the nearest background pixel. Numpy only.

## Run
```bash
cd ~/workspace/daily-builds
~/workspace/db-venv/bin/python -m distance_transform_chamfer.demo
~/workspace/db-venv/bin/python -m pytest tests/test_distance_transform_chamfer.py -q
```

## API
- `chamfer_distance_transform(binary, orthogonal=1.0, diagonal=None)` -> float array, 0 on background
- `distance_stats(binary, distances=None)` -> dict (count, max/mean/median distance, max location)
- `thickest_point(binary)` -> `(row, col, distance)`
