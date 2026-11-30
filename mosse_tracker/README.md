# MOSSE Tracker

MOSSE (Minimum Output Sum of Squared Error) correlation-filter
tracker (numpy only, FFT-based).

A filter is learned from a single frame: given the patch around the
target and a desired Gaussian response peaked at the target centre,
the filter is `H = sum(G * conj(F)) / sum(F * conj(F))` in the
Fourier domain, where `F` is the FFT of the pre-processed patch (log
transform, zero mean / unit variance, cosine window).  Tracking
correlates the filter with the patch at the last known position; the
response peak gives the new centre.  The filter is updated online
with a learning rate (default 0.125) so it adapts as the target
changes.  The search patch is three times the target size, so the
target stays in the flat middle of the cosine window.

## Run

```bash
python mosse_tracker/demo.py
python -m pytest tests/test_mosse_tracker.py -q
```

## Example

```python
from mosse_tracker import MosseTracker, track_sequence

boxes = track_sequence(frames, init_bbox=(10, 10, 10, 10))
```

Demo on a 12-frame 60×80 synthetic sequence: a bright 10×10 square
moving 2 px right and 1 px down per frame on a dark noisy
background.

## Example output

```
sequence: 12 frames, 60x80, square 10x10 moving (+2, +1) px/frame
final tracked box: (32, 21, 10, 10), true box: (32, 21, 10, 10)
mean centre error: 0.00 px (max 0.00 px)
mean box IoU: 1.000
The MOSSE correlation filter follows the square exactly across all 12 frames.
```
