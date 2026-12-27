# seam_carving_resize

Content-aware width reduction by seam carving: gradient-magnitude energy,
minimum-energy vertical seam by dynamic programming, repeated seam
removal. Numpy only.

Images are float arrays in `[0, 1]`, grayscale `(H, W)` or colour
`(H, W, 3)` (uint8 converted by /255). Only shrinking is supported.

## Run
```bash
cd ~/workspace/daily-builds
~/workspace/db-venv/bin/python -m seam_carving_resize.demo
~/workspace/db-venv/bin/python -m pytest tests/test_seam_carving_resize.py -q
```

## API
- `energy_map(image)` -> gradient magnitude per pixel
- `cumulative_energy(energy)`, `find_vertical_seam(energy)` -> column per row
- `remove_vertical_seam(image, seam)`, `mark_seam(image, seam)`
- `resize_width(image, target_width)` (alias `seam_carve_resize`)
