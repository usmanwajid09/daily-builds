# palindrome_analyzer

Palindrome checking, longest palindromic substring, and minimum
insertions to reach a palindrome. Standard library only.

## How it works

Text is normalised to lowercase alphanumerics first, so case, spaces,
and punctuation never matter. The longest palindromic substring uses
expand-around-center (O(n²) worst case, earliest tie wins) and is
returned in normalised form. `min_insertions` is interval DP
(O(n²) time/space), capped at 200 normalised characters.
`count_palindromic_substrings` counts occurrences, not distinct forms.

## Usage

```python
from palindrome_analyzer.palindrome_analyzer import (
    is_palindrome, longest_palindromic_substring, min_insertions)

is_palindrome("A man, a plan, a canal: Panama")  # True
longest_palindromic_substring("babad")           # 'bab'
min_insertions("abca")                           # 1
```

Empty/punctuation-only text and over-long DP input raise `ValueError`.

## Demo

```bash
python palindrome_analyzer/demo.py
```

## Limitations

Accented letters are distinct from unaccented ones; the DP cap means
long texts get `min_insertions=None` from `analyze` rather than an
answer.

## Tests

```bash
python -m pytest tests/test_palindrome_analyzer.py -q
```
