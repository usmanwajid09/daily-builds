# syllable_counter

Estimates English syllable counts with a vowel-group heuristic plus
silent-`e` / consonant+`le` / `-ed` / `-es` adjustments and a small
exception table for words like *poem* and *science*. Includes a
5-7-5 haiku checker.

```python
from syllable_counter import count_syllables, check_haiku
count_syllables("beautiful")   # 3
check_haiku(["An old silent pond",
             "A frog jumps into the pond",
             "Splash silence again"]).is_haiku  # True
```

Run `python syllable_counter/demo.py`; tests in `tests/test_syllable_counter.py`.
Stdlib only. Heuristic, so rare words may be off by one.
