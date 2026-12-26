# Otsu Thresholding

Otsu's automatic threshold from scratch with numpy: the grey level maximising between-class variance (equivalently minimising within-class variance), computed exactly from the 256-bin histogram, plus binarisation and class statistics / separability.

## Usage

```python
from otsu_thresholding import otsu_threshold, binarize
t = otsu_threshold(image)
mask = binarize(image)  # foreground = brighter class
```

## Demo

```bash
python otsu_thresholding/demo.py
```

## Tests

```bash
python -m pytest tests/test_otsu_thresholding.py -q
```

Numpy only; no OpenCV/scipy. Inputs are validated and raise `ValueError` with a clear message on bad shapes, non-finite values or out-of-range parameters.
