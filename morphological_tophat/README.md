# morphological_tophat

Grayscale erosion/dilation with a flat structuring element, opening,
closing, white top-hat (`image - opening`) and black-hat
(`closing - image`) transforms, from scratch with numpy.

Images are 2-D float arrays in `[0, 1]` (uint8 is converted by /255).

## Run
```bash
cd ~/workspace/daily-builds
~/workspace/db-venv/bin/python -m morphological_tophat.demo
~/workspace/db-venv/bin/python -m pytest tests/test_morphological_tophat.py -q
```

## API
- `make_structuring_element(size=3, shape="square"|"cross"|"disk")`
- `erode(image, se=None)`, `dilate(image, se=None)` — `se` is an odd size or binary array
- `opening(image, se)`, `closing(image, se)`
- `white_tophat(image, se)`, `blackhat(image, se)` (alias `black_tophat`)
