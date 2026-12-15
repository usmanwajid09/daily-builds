# gunning_fog_analyzer

Gunning Fog Analyzer: Gunning Fog Index: years of education needed, from sentence length and percent complex (3+ syllable) words, excluding proper nouns and -ed/-es-only words.

Formula: `Fog = 0.4 * ((words/sentences) + 100*(complex words/words)).`

Standard library only (`re`, `math`). Empty text, text with no words, and
non-string input raise `ValueError` with a clear message.

## Usage

```python
from gunning_fog_analyzer.gunning_fog_analyzer import analyze_text

result = analyze_text("The cat sat on the mat. The dog ran in the sun.")
print(result)
```

API: `analyze_text, gunning_fog_index, find_complex_words, is_complex_word, interpret_fog, count_syllables`.

## Demo

```bash
python gunning_fog_analyzer/demo.py
```

Compares a simple passage against a dense academic-style passage.

## Tests

```bash
python -m pytest tests/test_gunning_fog_analyzer.py -v
```
