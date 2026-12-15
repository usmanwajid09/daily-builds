# flesch_kincaid_analyzer

Flesch-Kincaid Analyzer: Flesch Reading Ease and Flesch-Kincaid Grade Level from average sentence length and average syllables per word (vowel-group syllable heuristic).

Formula: `Reading Ease = 206.835 - 1.015*ASL - 84.6*ASW (higher = easier); Grade = 0.39*ASL + 11.8*ASW - 15.59.`

Standard library only (`re`, `math`). Empty text, text with no words, and
non-string input raise `ValueError` with a clear message.

## Usage

```python
from flesch_kincaid_analyzer.flesch_kincaid_analyzer import analyze_text

result = analyze_text("The cat sat on the mat. The dog ran in the sun.")
print(result)
```

API: `analyze_text, flesch_reading_ease, flesch_kincaid_grade, interpret_reading_ease, interpret_grade, count_syllables, tokenize_words, split_sentences`.

## Demo

```bash
python flesch_kincaid_analyzer/demo.py
```

Compares a simple passage against a dense academic-style passage.

## Tests

```bash
python -m pytest tests/test_flesch_kincaid_analyzer.py -v
```
