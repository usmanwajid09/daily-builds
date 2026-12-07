# acronym_extractor

Extracts acronym-definition pairs from text in the Schwartz-Hearst
style, handling both `long form (ACRONYM)` and `ACRONYM (long form)`.
A pair is accepted only when the acronym letters match the initials of
the definition's content words (stopwords like *and*/*of* may be
skipped), so unrelated parentheticals are rejected. Results are
deduplicated in order of appearance.

```python
from acronym_extractor import extract_acronyms
extract_acronyms("The World Health Organization (WHO) said so.")
# [AcronymPair(acronym='WHO', definition='World Health Organization')]
```

Run `python acronym_extractor/demo.py`; tests in
`tests/test_acronym_extractor.py`. Stdlib only.
