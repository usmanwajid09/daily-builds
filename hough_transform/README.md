# Hough Transform (Lines)

Hough transform for straight lines from scratch with numpy: every edge pixel votes for rho = x*cos(theta) + y*sin(theta); accumulator peaks (greedily extracted with neighbourhood suppression) are the detected lines.

## Usage

```python
from hough_transform import detect_lines
lines = detect_lines(edge_map, threshold=30)  # [(rho, theta_deg, votes), ...]
```

## Demo

```bash
python hough_transform/demo.py
```

## Tests

```bash
python -m pytest tests/test_hough_transform.py -q
```

Numpy only; no OpenCV/scipy. Inputs are validated and raise `ValueError` with a clear message on bad shapes, non-finite values or out-of-range parameters.
