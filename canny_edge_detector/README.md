# Canny Edge Detector

Classic Canny pipeline from scratch with numpy: Gaussian smoothing, Sobel gradients, non-maximum suppression, double threshold and hysteresis tracking. Returns a boolean one-pixel-wide edge map.

## Usage

```python
from canny_edge_detector import detect_edges
edges = detect_edges(image, sigma=1.0, low_threshold=50, high_threshold=150)
```

## Demo

```bash
python canny_edge_detector/demo.py
```

## Tests

```bash
python -m pytest tests/test_canny_edge_detector.py -q
```

Numpy only; no OpenCV/scipy. Inputs are validated and raise `ValueError` with a clear message on bad shapes, non-finite values or out-of-range parameters.
