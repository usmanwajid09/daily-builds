# Image Mosaic

Build a photomosaic from a target image using a library of small
synthetic tiles (numpy + stdlib only — no scipy, cv2 or matplotlib).

## What it does

The target image is split into 16x16 cells. Each cell is replaced by
the tile whose **mean RGB colour** is closest (Euclidean distance) to
the cell's mean colour, so the mosaic reproduces the target's colours
and large shapes at tile resolution while each cell shows a distinct
little pattern (solid colour, gradient, stripes, checkerboard, circle
or noise).

The tile library is generated synthetically: base colours step through
a coarse RGB grid ({0, 85, 170, 255} per channel, all 64 combinations),
so the tile mean colours cover the colour space.

## How it works

- `generate_tile_library(n_tiles=64, tile_size=16, seed=0)` — returns
  a list of `n_tiles` synthetic `tile_size` x `tile_size` x 3 uint8
  tiles. Tile `i` depends only on `i`, so a smaller library is a
  prefix of a larger one.
- `tile_mean_colours(tiles)` — mean RGB per tile, as a float64
  `(n, 3)` array.
- `build_mosaic(target, tiles, tile_size=16)` — returns
  `(mosaic, tile_indices)`: the mosaic (uint8, same shape as the
  target) and a 2D array with one chosen tile index per cell.
  If the target height/width are not multiples of `tile_size`, the
  target is cropped to the largest multiple (excess rows/columns on
  the bottom/right are dropped).
- `mosaic_error(target, mosaic)` — mean absolute error per channel
  between target and mosaic (0–255).

Invalid inputs raise `ValueError` with a clear message: a target that
is not a 3D `(H, W, 3)` array, an empty target or tile list, tiles of
differing sizes, tiles whose size does not match `tile_size`, or a
non-positive `tile_size`.

## How to run

```bash
python image_mosaic/demo.py        # from the repo root, or anywhere
python -m pytest tests/test_image_mosaic.py -q
```

## Example output

```
$ python image_mosaic/demo.py
Target shape: (128, 128, 3)
Mosaic shape: (128, 128, 3)
Tile size: 16x16, cells: 8x8 = 64
Tiles in library: 64
Distinct tiles used: 20
Mean absolute error: 33.85 (per channel, 0-255)
```

The demo builds a synthetic 128x128 target (red/green gradients, a
blue disc, a yellow rectangle and a white diagonal stripe) and
mosaics it with the 64-tile library: 20 different tiles are used
across the 64 cells and the mean absolute error is 33.85 per channel.
