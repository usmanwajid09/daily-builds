# alliteration_detector

Alliteration runs/score and assonance detection. Standard library only.

## How it works

Alliteration is about sound, so initial spelling is mapped to a rough
initial sound first: `ph` → f (phone/fun alliterate), `kn`/`gn` → n,
`wr` → r, `ps` → s, soft `c` → s, soft `g` → j, `x` → z, and
`sh`/`ch`/`th`/`wh`/`qu` stay as units. A **run** is consecutive words
sharing that sound; the **score** is the fraction of adjacent word
pairs that match. **Assonance** (bonus) groups words by first vowel
letter.

## Usage

```python
from alliteration_detector.alliteration_detector import (
    initial_sound, find_alliteration_runs, alliteration_score, find_assonance)

initial_sound("phone")  # 'f'
find_alliteration_runs("Peter Piper picked peppers")
# [{'sound': 'p', 'words': ['peter', 'piper', 'picked', 'peppers'],
#   'start_index': 0, 'length': 4}]
alliteration_score("big bad bear")  # 1.0
```

Word-less text and `min_run`/`min_count` below 2 raise `ValueError`.

## Demo

```bash
python alliteration_detector/demo.py
```

## Limitations

A spelling heuristic: `ch` in *chorus* is really k, silent letters
beyond the listed prefixes are missed, and stress — which decides
real alliteration — is not modelled. Assonance uses the first vowel
letter, not the stressed vowel sound.

## Tests

```bash
python -m pytest tests/test_alliteration_detector.py -q
```
