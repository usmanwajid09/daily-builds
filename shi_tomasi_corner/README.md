# Shi-Tomasi Corner Detector

Good-features-to-track corner detection from scratch (numpy only). The structure tensor of Sobel gradients is summed over a block; the score is its smaller eigenvalue — large only where intensity changes in both directions. Corners pass a relative `quality_level` threshold and greedy NMS enforcing `min_distance`.

```python
from shi_tomasi_corner import detect_corners, corner_response
corners = detect_corners(image, max_corners=100, quality_level=0.01, min_distance=5)  # (N,3) row,col,score
```

Grayscale or (H,W,3) RGB input; invalid images/parameters raise `ValueError`.

Demo: `python shi_tomasi_corner/demo.py` · Tests: `python -m pytest tests/test_shi_tomasi_corner.py -q`
