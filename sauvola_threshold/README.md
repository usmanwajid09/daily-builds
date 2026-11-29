# sauvola_threshold

Sauvola local adaptive thresholding for document binarization. Each
pixel gets its own threshold from the mean `m` and standard deviation
`s` in a local window:

```text
T(x, y) = m(x, y) * (1 + k * (s(x, y) / R - 1))
```

Pixels darker than their local threshold are ink (foreground). Local
mean and variance come from integral images, so the cost is independent
of window size. This handles uneven illumination that defeats a single
global threshold.

## Run

```bash
python sauvola_threshold/demo.py
python -m pytest tests/test_sauvola_threshold.py -q
```

## Example output

```text
Sauvola accuracy vs ground truth: 1.0000
ink pixels found: 3528 (true: 3528)
threshold range: 46.2 .. 170.4
threshold at dark end (row 60, col 150): 52.7
threshold at bright end (row 60, col 5): 153.8
global threshold (128) accuracy: 0.8021
ink pixels on blank page: 0
```

On a synthetic page whose illumination fades from 255 (left) to 90
(right), Sauvola recovers every ink pixel exactly, while a global
threshold of 128 scores only 0.8021 because it mistakes the dim paper
for ink.

## API

- `sauvola_threshold(image, window_size=15, k=0.5, R=128.0)` — returns `(binary, threshold)`; `binary` is True for ink.
- `binarize(image, ...)` — same binarization, boolean array only.
- `local_mean_std(image, window_size=15)` — returns `(mean, std)` maps.

Only NumPy and the standard library are used.
