# dale_chall_analyzer

Dale-Chall Analyzer: Dale-Chall readability: difficulty from the percent of words not on an embedded familiar-word list (300+ common words; simple inflections count as familiar), plus sentence length.

Formula: `Raw = 0.1579*PDW + 0.0496*ASL; adjusted = Raw + 3.6365 when PDW > 5.`

Standard library only (`re`, `math`). Empty text, text with no words, and
non-string input raise `ValueError` with a clear message.

## Usage

```python
from dale_chall_analyzer.dale_chall_analyzer import analyze_text

result = analyze_text("The cat sat on the mat. The dog ran in the sun.")
print(result)
```

API: `analyze_text, dale_chall_score, find_difficult_words, is_familiar_word, interpret_dale_chall, FAMILIAR_WORDS`.

## Demo

```bash
python dale_chall_analyzer/demo.py
```

Compares a simple passage against a dense academic-style passage.

## Tests

```bash
python -m pytest tests/test_dale_chall_analyzer.py -v
```
