# soundex_encoder

Soundex phonetic encoding and fuzzy name matching. Implements the
classic American Soundex algorithm: the first letter is kept,
consonants map to digits 1-6, vowels and H/W are dropped (H and W
do not break runs of equal codes), adjacent equal codes collapse,
and the result is padded or truncated to 4 characters. Names that
sound alike share a code, so misspelled names can still be matched.

## Usage

```python
from soundex_encoder.model import encode, soundex_match, find_matches

print(encode("Robert"))   # 'R163'
print(encode("Rupert"))   # 'R163'
print(soundex_match("Smith", "Smyth"))  # True
print(find_matches("Smith", ["Smith", "Smyth", "Schmidt", "Alice"]))
# [('Smith', 'S530'), ('Smyth', 'S530'), ('Schmidt', 'S530')]
```

`encode()` raises `TypeError` for a non-string and `ValueError`
for an empty name or one containing non-letters.

## Demo

```bash
python soundex_encoder/demo.py
```

Example output:

```
Soundex codes:
  Robert     -> R163
  Rupert     -> R163
  Smith      -> S530
  Smyth      -> S530
  Ashcraft   -> A261
  Tymczak    -> T522
matches for "Robert" (R163): 3 -> Robert, Rupert, Roberto
matches for "Smith" (S530): 3 -> Smith, Smyth, Schmidt
Robert ~ Rupert: True
```

## Tests

```bash
python -m pytest tests/test_soundex_encoder.py -q
```

13 tests: classic reference codes (Robert R163, Tymczak T522,
Pfister-style collapsing), case handling, vowel/H-W rules,
matching, and input validation.
