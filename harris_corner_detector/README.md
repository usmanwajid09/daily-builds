# Harris Corner Detector

Harris corners from scratch with numpy: structure tensor from smoothed Sobel gradient moments, response R = det(M) - k*trace(M)^2, greedy non-maximum suppression with a minimum separation.

## Usage

```python
from harris_corner_detector import detect_corners
corners = detect_corners(image)  # [(y, x, response), ...] strongest first
```

## Demo

```bash
python harris_corner_detector/demo.py
```

## Tests

```bash
python -m pytest tests/test_harris_corner_detector.py -q
```

Numpy only; no OpenCV/scipy. Inputs are validated and raise `ValueError` with a clear message on bad shapes, non-finite values or out-of-range parameters.
