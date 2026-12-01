# text_augmentation

NLP data augmentation: make new training sentences from old ones.
Four classic EDA-style operations, all driven by a small built-in
synonym map (no external dictionary needed):

- synonym swap: replace a word with one of its synonyms
- random deletion: drop a word (never a protected key word, and
  never so many that the sentence collapses)
- random swap: swap the positions of two words
- random insertion: insert a synonym of an existing word

`keep_words` protects the content words that must survive in every
variant, so augmented sentences still carry the original meaning.
Augmentation is seeded, so the same seed always gives the same
variants.

## Usage

```python
from text_augmentation.model import TextAugmenter

augmenter = TextAugmenter(seed=42)
variants = augmenter.augment(
    "Learning python programming is fun and easy for beginners",
    n=4, keep_words={"python", "programming", "learning"})
print(variants[0])
# "Learning python programming is entertaining and easy for beginners"
```

`augment()` raises `ValueError` for empty text, `n < 1`, or a keep
word that does not appear in the text.

## Demo

```bash
python text_augmentation/demo.py
```

Example output:

```
original: Learning python programming is fun and easy for beginners
  variant 1: Learning python programming is entertaining and easy for beginners
    key words kept: True
  variant 2: Learning python programming is fun and easy beginners
    key words kept: True
  variant 3: Learning python programming is enjoyable and easy for beginners
    key words kept: True
  variant 4: Learning python programming is easy for beginners
    key words kept: True
```

## Tests

```bash
python -m pytest tests/test_text_augmentation.py -q
```

12 tests: variant count, key-word protection in every variant,
determinism for a fixed seed, each operation in isolation, and
input validation.
