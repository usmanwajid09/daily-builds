# temperature_scaling

Calibrate a classifier's confidence with a single learned temperature
(Guo et al., 2017): divide logits by T before the softmax. T > 1
softens an over-confident model, T < 1 sharpens an under-confident
one, and the argmax — hence accuracy — never changes. T is fitted by
minimising negative log-likelihood on held-out logits/labels with a
golden-section search over log T. Pure numpy.

## API

- `softmax(logits, temperature=1.0)` — row-wise, numerically stable.
- `nll(logits, labels, temperature=1.0)` — mean negative log-likelihood.
- `expected_calibration_error(probs, labels, n_bins=10)` — ECE:
  confidence-binned |accuracy − confidence|, weighted by bin size.
- `fit_temperature(logits, labels, bounds=(0.05, 20.0))` — learned T.
- `calibrate(logits, labels)` — dict with `temperature`,
  `nll_before/after`, `ece_before/after`, `accuracy`, sizes.

Logits must be a finite 2-D array `(n_samples, n_classes>=2)`; labels
integer class indices in range; temperature/bounds positive. Anything
else raises `ValueError` with a specific message.

## Demo

```bash
python temperature_scaling/demo.py
```

Simulates logits inflated 3×; the learned T recovers ≈3 and ECE/NLL
drop while accuracy stays put.

## Tests

```bash
python -m pytest tests/test_temperature_scaling.py -q
```
