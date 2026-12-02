# Traffic Light Detector

Detects lit traffic lights in a scene using **colour segmentation**
plus a **circularity / shape check** — pure numpy, no OpenCV:

1. Each colour is segmented by RGB rules: red (R high, G/B low),
   yellow (R/G high, B low), green (G high, R/B low).
2. Each colour mask is split into 4-connected components.
3. Components smaller than `min_area` are dropped; the rest are scored
   on circularity (bounding-box fill ratio near π/4 and near-square
   aspect) and size, giving a confidence in 0–1.

`detect()` returns one dict per light — state (`red` / `yellow` /
`green`), bounding box `(x, y, w, h)`, pixel area and confidence —
sorted by confidence. `detect_state()` returns the state of the most
confident light, or `None` when no light is found.

## How to run

```bash
python traffic_light_detector/demo.py
```

The demo builds synthetic night scenes with a vertical traffic light
(only one lamp lit per scene) and detects the lit lamp.

## Example output

```
Scene with red lit: 1 detection(s)
  state=red bbox=(45, 25, 31, 31) area=709 confidence=0.9818
  -> detected state: red (expected red) OK

Scene with yellow lit: 1 detection(s)
  state=yellow bbox=(45, 85, 31, 31) area=709 confidence=0.9818
  -> detected state: yellow (expected yellow) OK

Scene with green lit: 1 detection(s)
  state=green bbox=(45, 145, 31, 31) area=709 confidence=0.9818
  -> detected state: green (expected green) OK

Empty night scene: 0 detection(s) (expected 0)
```

## Tests

```bash
python -m pytest tests/test_traffic_light_detector.py
```

13 tests, all passing.
