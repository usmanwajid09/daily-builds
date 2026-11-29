# text_normalizer

Text normalization: unicode cleanup, contraction expansion, small
number-to-words conversion, whitespace/punctuation cleanup and case
handling. Standard library only — no new dependencies.

## What it does

- **Unicode cleanup** — NFKC normalization, smart quotes/dashes to
  ASCII, non-breaking spaces to spaces, control characters dropped.
- **Contraction expansion** — "can't" → "cannot", "I've" → "I have",
  plus informal forms ("gonna" → "going to").
- **Numbers to words** — integers 0–999 spelled out ("42" →
  "forty-two"); larger numbers are left untouched.
- **Punctuation/whitespace** — repeated punctuation collapsed
  ("!!!" → "!"), runs of whitespace collapsed to one space.
- **Case handling** — `lower`, `upper`, `title`, `sentence`, or
  `preserve`.
- **Options** — `TextNormalizer` lets you turn each step on/off
  (e.g. `remove_punctuation=True`, `strip_accents=True`).

Bad input raises clear errors: `ValueError` for empty or
whitespace-only text, `TypeError` for non-strings,
`number_to_words` raises `ValueError` outside 0–999.

## How to run

```bash
python text_normalizer/demo.py
python -m pytest tests/test_text_normalizer.py -q
```

## Example output

```
Raw:        'I’ve got 3 cats—and I can’t believe it!!!   They’re   so   cute…'
Normalized: 'i have got three cats-and i cannot believe it! they are so cute.'

Raw:        "  DON'T   shout!!!   I have 42   apples and 7 oranges.  "
Normalized: 'do not shout! i have forty-two apples and seven oranges.'

Numbers 0..999 -> words:
    0 -> zero
    7 -> seven
   21 -> twenty-one
   42 -> forty-two
  100 -> one hundred
  115 -> one hundred fifteen
  999 -> nine hundred ninety-nine

Case handling (sentence case):
  'Hello world. This is a test.'

No contraction expansion / keep punctuation:
  "i can't wait!!! it's five o'clock."

Strip accents:
  'cafe resume naive'
```
