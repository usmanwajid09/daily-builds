# jaro_winkler_similarity

Jaro similarity (matching window + transpositions) and Jaro-Winkler
(prefix boost 0.1, max prefix 4, applied only above the 0.7 boost
threshold), plus distance variants and a `best_match` helper over
candidates. Case-sensitive; stdlib only.

## Usage

```python
from jaro_winkler_similarity.jaro_winkler import jaro, jaro_winkler, best_match

jaro("MARTHA", "MARHTA")            # 0.9444
jaro_winkler("MARTHA", "MARHTA")    # 0.9611
best_match("Usman Wajd", ["Usman Wajid", "Hassan Wajid"])
```

Two empty strings score 1.0, one empty scores 0.0. Invalid
`prefix_weight` / `boost_threshold` / `max_prefix` / `threshold`
raise `ValueError`; `best_match` returns `None` below its threshold.

## Demo

```bash
python jaro_winkler_similarity/demo.py
```

## Tests

```bash
python -m pytest tests/test_jaro_winkler_similarity.py -q
```
