# histogram_equalization_scratch

Histogram computation, CDF, and histogram equalization from scratch with
numpy, plus contrast metrics (std, entropy, dynamic range) to compare
before/after.

Images are 2-D float arrays in `[0, 1]` (uint8 converted by /255);
a constant image is returned unchanged.

## Run
```bash
cd ~/workspace/daily-builds
~/workspace/db-venv/bin/python -m histogram_equalization_scratch.demo
~/workspace/db-venv/bin/python -m pytest tests/test_histogram_equalization_scratch.py -q
```

## API
- `compute_histogram(image, num_bins=256)` -> `(counts, bin_centres)`
- `compute_cdf(counts)` -> normalized CDF
- `equalization_mapping(image, num_bins=256)` -> lookup table
- `equalize_histogram(image, num_bins=256)` -> equalized image
- `contrast_metrics(image)` -> dict
