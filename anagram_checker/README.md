# anagram_checker

Anagram checking, grouping, and near-anagram detection. Standard
library only.

## How it works

The **signature** of a text is its letters sorted (`listen` →
`eilnst`); equal signatures mean anagrams. Comparison is
case-insensitive and ignores spaces/punctuation/digits, so phrases
work. A **near-anagram** differs by exactly one letter: one
substitution (`cat`/`bat`) or one insertion/deletion (`cat`/`cats`).
`group_anagrams` buckets a word list by signature.

## Usage

```python
from anagram_checker.anagram_checker import is_anagram, group_anagrams, is_near_anagram

is_anagram("Dormitory", "dirty room")   # True
is_near_anagram("cat", "cats")          # True
group_anagrams(["listen", "silent", "dog"])  # {'eilnst': ['listen', 'silent']}
```

Texts with no letters and non-list word lists raise `ValueError`.

## Demo

```bash
python anagram_checker/demo.py
```

## Limitations

Accented letters are distinct (`é` ≠ `e`); no Unicode folding or
dictionary lookup — it checks letter multisets, not whether a result
is a real word.

## Tests

```bash
python -m pytest tests/test_anagram_checker.py -q
```
