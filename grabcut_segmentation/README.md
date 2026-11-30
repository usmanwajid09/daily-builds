# GrabCut Segmentation

GrabCut-style foreground segmentation for grayscale images (numpy only).

The loop mirrors GrabCut: a user rectangle seeds probable foreground /
background, a small Gaussian mixture model (GMM, 2 components per
class by default) is fitted to each class, and labels are re-assigned
by minimising an energy with a GMM data term plus a smoothness term
that penalises neighbouring pixels taking different labels.  The
minimisation uses iterated conditional modes (ICM) sweeps, a graph-cut
approximation.  Everything outside the rectangle stays background.

## Run

```bash
python grabcut_segmentation/demo.py
python -m pytest tests/test_grabcut_segmentation.py -q
```

## Example

```python
from grabcut_segmentation import segment, iou_score

mask = segment(image, rect=(18, 8, 62, 52), n_components=2, n_iter=10)
score = iou_score(mask, ground_truth_disc)
```

Demo on a 60×80 synthetic image: a bright disc (~190) on a dark
background (~90) with Gaussian noise, segmented from a loose
rectangle around the disc.

## Example output

```
image: 60x80 grayscale, disc = 1009 px, rect = (18, 8, 62, 52)
segmented foreground: 1009 px
IoU vs ground truth disc: 1.000
GrabCut-style GMM + smoothness labelling recovers the disc almost exactly.
```
