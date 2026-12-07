# coreference_simple

Links pronouns to their most likely antecedent using a small lexicon
(known first names with gender, common neuter nouns, plural nouns,
plus unknown capitalized words) and heuristics: gender/number
agreement as a hard filter, recency, sentence distance, and a bonus
for subject-position candidates.

```python
from coreference_simple import resolve_coreference
resolve_coreference("Mary picked up the book. She opened it.")
# [Mention(pronoun='She', antecedent='Mary', ...),
#  Mention(pronoun='it', antecedent='book', ...)]
```

Run `python coreference_simple/demo.py`; tests in
`tests/test_coreference_simple.py`. Stdlib only; a heuristic baseline,
not a learned model.
