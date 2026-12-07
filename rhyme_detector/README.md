# rhyme_detector

Decides whether words rhyme using a small embedded pronouncing
dictionary (phonetic endings like `light`/`night` -> `AYT`) with a
normalized-spelling fallback for unknown words (silent `e` stripped,
digraphs folded, ending taken from the last vowel group). Also labels
a poem's rhyme scheme (`ABAB`, `AABB`, ...).

```python
from rhyme_detector import do_rhyme, rhyme_scheme
do_rhyme("love", "dove")   # True
do_rhyme("love", "move")   # False (slant rhyme only)
rhyme_scheme(["... day", "... light", "... way", "... night"])  # "ABAB"
```

Run `python rhyme_detector/demo.py`; tests in `tests/test_rhyme_detector.py`.
Stdlib only.
