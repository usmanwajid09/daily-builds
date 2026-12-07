# collocation_finder

Finds bigram collocations in a corpus (raw text or token list) and
scores each pair with pointwise mutual information (PMI), Pearson's
chi-square, and the log-likelihood ratio G^2, computed from the 2x2
contingency table. Stopwords are filtered by default.

```python
from collocation_finder import find_collocations
find_collocations(text, min_count=2, top_n=5, measure="log_likelihood")
# [Collocation(bigram=('machine', 'learning'), count=..., pmi=..., ...), ...]
```

Run `python collocation_finder/demo.py`; tests in
`tests/test_collocation_finder.py`. Stdlib only.
