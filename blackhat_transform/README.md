# Black-Hat Transform

Black-hat morphological transform for grayscale images (numpy only).

The black-hat transform is `closing(image) - image`: a closing
(dilation then erosion) fills in dark features smaller than the
structuring element, so subtracting the original image leaves exactly
those dark features -- thin dark cracks, small dark spots -- bright
on a near-zero background.  It is the complement of the white-hat
(top-hat) transform, which finds bright features.  `erode`, `dilate`,
`opening` and `closing` with a square structuring element are
included.

## Run

```bash
python blackhat_transform/demo.py
python -m pytest tests/test_blackhat_transform.py -q
```

## Example

```python
from blackhat_transform import blackhat_transform, detect_dark_features

response = blackhat_transform(image, kernel_size=5)
dark_mask = detect_dark_features(image, kernel_size=5)
```

Demo on a 60×80 synthetic image: bright background (~200), a thin
dark horizontal crack (60 px), a small dark spot (13 px), and a
bright spot as a control (correctly ignored).

## Example output

```
image: 60x80 grayscale, crack = 60 px, spot = 13 px
black-hat response: max = 143.9, mean = 4.81
detected dark-feature pixels: 73
crack recovered: 100%, spot recovered: 100%
The closing fills the thin dark crack and the small spot, so closing minus image highlights exactly those features.
```
