# Moravec Corner Detector

Moravec corner detection from scratch (numpy only). A window is shifted in 8 directions (or 4); the response is the minimum SSD over shifts — large only at corners, small on edges, zero when flat. Corners pass a relative `quality_level` threshold and greedy NMS enforcing `min_distance`.

```python
from moravec_corner import detect_corners, moravec_response
corners = detect_corners(image, max_corners=100, quality_level=0.01, min_distance=5, directions=8)
```

Grayscale or (H,W,3) RGB input; invalid images/parameters raise `ValueError`.

Demo: `python moravec_corner/demo.py` · Tests: `python -m pytest tests/test_moravec_corner.py -q`
