# rhyme_finder

Rhyme detection and poem rhyme-scheme analysis. Standard library only.

## How it works

A word's **rhyme key** is everything from its last vowel cluster to
the end, after dropping a silent final `e`: `cat`/`hat` → `at`,
`night`/`light` → `ight`, `cake`/`bake` → `ak`, `sky` → `y` (y is the
fallback vowel). Pairs classify as `identical`, `perfect` (same key),
`slant` (keys share the vowel cluster xor the coda, e.g. `cat`/`cap`
or `cat`/`bit`), or `none`. `rhyme_scheme` labels poem lines by their
end words' keys in first-appearance order (`ABAB`, `AABB`, ...).

## Usage

```python
from rhyme_finder.rhyme_finder import rhyme_key, rhyme_type, find_rhymes, rhyme_scheme

rhyme_key("night")                       # 'ight'
rhyme_type("cat", "cap")                 # 'slant'
find_rhymes("cat", ["hat", "cap", "dog"])  # ['hat']
rhyme_scheme(["... door", "... rain", "... more", "... rain"])  # 'ABAB'
```

Empty/non-letter words and empty poems raise `ValueError`.

## Demo

```bash
python rhyme_finder/demo.py
```

## Limitations

An orthographic heuristic, not a pronouncing dictionary: it thinks
*love*/*move* rhyme perfectly, cannot tell *through* from *though*,
and ignores stress. Good for regularly-spelled verse, not ground truth.

## Tests

```bash
python -m pytest tests/test_rhyme_finder.py -q
```
