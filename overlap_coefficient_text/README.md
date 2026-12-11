# overlap_coefficient_text

Overlap coefficient over token sets, from scratch:
`|A∩B| / min(|A|,|B|)`. It is 1.0 whenever one text's tokens are a
subset of the other's — ideal for short-query-in-long-document
search, where Jaccard would punish the size difference. Also
provides asymmetric `containment`, `is_contained`, `jaccard` for
comparison, and a `search` ranker. Stdlib only.

## Usage

```python
from overlap_coefficient_text.overlap_coefficient_text import (
    overlap_coefficient, containment, search)

overlap_coefficient("machine learning", "intro to machine learning models")  # 1.0
containment("machine learning models", "machine learning")  # 0.667
search("machine learning", ["cooking tips", "machine learning 101"])
```

Inputs may be raw strings (tokenised on alphanumeric runs,
lowercased by default) or iterables of tokens. Duplicate tokens are
ignored. Two empty inputs score 1.0, one empty scores 0.0.

## Demo

```bash
python overlap_coefficient_text/demo.py
```

## Tests

```bash
python -m pytest tests/test_overlap_coefficient_text.py -q
```
