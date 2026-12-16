# automated_readability_index

Automated Readability Index (ARI): estimates a US grade level and typical
reader age from characters per word and words per sentence — no syllable
counting needed.

Formula: `ARI = 4.71 * (characters / words) + 0.5 * (words / sentences) - 21.43`
(characters = letters and digits). The raw score is rounded up and clamped
to the published grade 1-14 table (grade 1 ≈ age 5-6, grade 14 ≈ professor).

Standard library only (`re`, `math`). Empty text, text with no words, and
non-string input raise `ValueError` with a clear message.

## Usage

```python
from automated_readability_index.automated_readability_index import analyze_text

result = analyze_text("The cat sat on the mat. The dog ran in the sun.")
print(result["ari_score"], result["interpretation"])
```

API: `analyze_text, automated_readability_index, ari_from_counts,
interpret_ari, count_characters, count_syllables, tokenize_words,
split_sentences`.

## Demo

```bash
python automated_readability_index/demo.py
```

Compares a simple passage against a dense academic-style passage.

## Tests

```bash
python -m pytest tests/test_automated_readability_index.py -v
```
