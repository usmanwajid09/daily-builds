# template_matching_ncc

Template matching by normalized cross-correlation (NCC), from scratch
with numpy sliding windows. NCC scores lie in `[-1, 1]` and are invariant
to affine brightness/contrast changes of the matched patch.

Image/template are 2-D float arrays in `[0, 1]` (uint8 converted by /255);
the template must fit inside the image and have non-zero variance.

## Run
```bash
cd ~/workspace/daily-builds
~/workspace/db-venv/bin/python -m template_matching_ncc.demo
~/workspace/db-venv/bin/python -m pytest tests/test_template_matching_ncc.py -q
```

## API
- `ncc_score_map(image, template)` -> score for each top-left position
- `match_template(image, template)` -> `(row, col, score)`
- `find_best_match(image, template)` -> dict incl. score map
- `top_matches(image, template, k=3, min_distance=5)`
