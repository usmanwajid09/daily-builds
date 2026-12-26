# word_break_dp

Word break by prefix DP in O(n * L) (L = longest dictionary word):
decide segmentability, count segmentations, enumerate them with a
limit, and find a fewest-words segmentation.

## API
- `can_break(s, words) -> bool`
- `count_segmentations(s, words) -> int`
- `all_segmentations(s, words, limit=100) -> list[list[str]]`
- `min_word_segmentation(s, words) -> list[str] | None`

Empty string: `can_break` is True, count is 1, fewest is `[]`.
Invalid input (non-string `s`, empty/non-string words, bad limit)
raises `ValueError`.

## Run
```bash
python -m word_break_dp.demo
python -m pytest tests/test_word_break_dp.py -q
```
