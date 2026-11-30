# roman_urdu_transliterator

Roman Urdu <-> Urdu script transliteration (dictionary-based,
UTF-8). Converts between Roman Urdu (Urdu written with Latin
letters, as commonly typed in chats) and Urdu script. A built-in
dictionary covers common greetings, pronouns, verbs and everyday
nouns; words outside the dictionary pass through unchanged, and
punctuation is mapped too (`,` -> `،`, `?` -> `؟`).

## Usage

```python
from roman_urdu_transliterator.model import (
    roman_to_urdu, urdu_to_roman, transliterate,
)

print(roman_to_urdu("salam dost, kaisa hai tumhara din?"))
# 'سلام دوست، کیسا ہے تمہارا دن؟'
print(urdu_to_roman("سلام دوست، کیسا ہے تمہارا دن؟"))
# 'salam dost, kaisa hai tumhara din?'
print(transliterate("salam", "roman-to-urdu"))  # 'سلام'
```

Empty text raises `ValueError`, a non-string raises `TypeError`,
and an unknown direction raises `ValueError`. Note: where two
Roman spellings share one Urdu word (`main`/`mein` -> `میں`),
the Urdu-to-Roman direction returns `mein`.

## Demo

```bash
python roman_urdu_transliterator/demo.py
```

Example output:

```
Roman Urdu -> Urdu script:
  salam      -> سلام
  dost       -> دوست
  shukriya   -> شکریہ
  mohabbat   -> محبت
  zindagi    -> زندگی
Urdu script -> Roman Urdu:
  سلام       -> salam
  دوست       -> dost
  شکریہ      -> shukriya
  محبت       -> mohabbat
  زندگی      -> zindagi
sentence: 'salam dost, kaisa hai tumhara din?'
  -> Urdu:  'سلام دوست، کیسا ہے تمہارا دن؟'
sentence: 'سلام دوست، کیسا ہے تمہارا دن؟'
  -> Roman: 'salam dost, kaisa hai tumhara din?'
round-trip exact: True
```

## Tests

```bash
python -m pytest tests/test_roman_urdu_transliterator.py -q
```

11 tests: single words and sentences in both directions,
exact round-trip, unknown-word pass-through, case handling,
direction dispatch, and input validation.
