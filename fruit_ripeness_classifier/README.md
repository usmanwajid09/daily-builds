# Fruit Ripeness Classifier

Classifies a fruit image as **unripe**, **ripe** or **overripe** from
colour features, using **k-nearest neighbours** (k=3, implemented by
hand with numpy — no sklearn):

- **Features**: mean hue (averaged on the unit circle so red hues near
  0°/360° don't cancel out), mean saturation, and the green/red channel
  ratio. RGB→HSV conversion is implemented in numpy.
- **Training data**: a built-in 15-point feature set (5 per class).
  `with_default_data()` returns a ready-to-use classifier; `fit()`
  accepts any (n, 3) feature array.
- Features are standardised (z-score) before the distance is computed;
  the result reports the label, the vote confidence and the nearest
  neighbour distances.

## How to run

```bash
python fruit_ripeness_classifier/demo.py
```

The demo classifies 9 synthetic fruit images (3 per class, seeded
noise on green / red / dull-brown base colours).

## Example output

```
unripe fruit #1: hue=120.0 sat=0.703 green/red=3.003 -> unripe (confidence 1.00) OK
unripe fruit #2: hue=120.2 sat=0.707 green/red=3.034 -> unripe (confidence 1.00) OK
unripe fruit #3: hue=120.2 sat=0.705 green/red=3.040 -> unripe (confidence 1.00) OK
ripe fruit #1: hue=1.7 sat=0.829 green/red=0.216 -> ripe (confidence 1.00) OK
ripe fruit #2: hue=1.8 sat=0.830 green/red=0.217 -> ripe (confidence 1.00) OK
ripe fruit #3: hue=1.8 sat=0.829 green/red=0.218 -> ripe (confidence 1.00) OK
overripe fruit #1: hue=34.6 sat=0.500 green/red=0.786 -> overripe (confidence 1.00) OK
overripe fruit #2: hue=34.4 sat=0.500 green/red=0.784 -> overripe (confidence 1.00) OK
overripe fruit #3: hue=34.2 sat=0.498 green/red=0.783 -> overripe (confidence 1.00) OK

Accuracy on 9 synthetic fruit images: 9/9 = 1.000
```

## Tests

```bash
python -m pytest tests/test_fruit_ripeness_classifier.py
```

15 tests, all passing.
