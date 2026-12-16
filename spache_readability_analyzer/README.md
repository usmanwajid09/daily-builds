# spache_readability_analyzer

Spache Readability Formula: grade level for primary-school texts (grades
1-4) from sentence length and the percent of words not on a familiar-word
list. This module embeds a subset (a few hundred very common words) of the
original ~1,000-word list, so grades run somewhat higher than with the full
list; simple inflections of familiar words count as familiar.

Formula: `Grade = 0.141 * ASL + 0.086 * PDW + 0.839`
(ASL = words per sentence, PDW = percent unfamiliar words).

Standard library only (`re`, `math`). Empty text, text with no words, and
non-string input raise `ValueError` with a clear message.

## Usage

```python
from spache_readability_analyzer.spache_readability_analyzer import analyze_text

result = analyze_text("The cat sat on the mat. The dog ran in the sun.")
print(result["grade_level"], result["interpretation"])
```

API: `analyze_text, spache_score, spache_from_counts, find_unfamiliar_words,
is_familiar_word, interpret_spache, count_syllables, tokenize_words,
split_sentences, FAMILIAR_WORDS`.

## Demo

```bash
python spache_readability_analyzer/demo.py
```

Compares a simple passage against a dense academic-style passage.

## Tests

```bash
python -m pytest tests/test_spache_readability_analyzer.py -v
```
