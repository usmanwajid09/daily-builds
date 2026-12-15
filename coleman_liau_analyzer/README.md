# coleman_liau_analyzer

Coleman-Liau Analyzer: Coleman-Liau Index: grade level from letters per 100 words (L) and sentences per 100 words (S) — no syllable counting.

Formula: `Index = 0.0588*L - 0.296*S - 15.8.`

Standard library only (`re`, `math`). Empty text, text with no words, and
non-string input raise `ValueError` with a clear message.

## Usage

```python
from coleman_liau_analyzer.coleman_liau_analyzer import analyze_text

result = analyze_text("The cat sat on the mat. The dog ran in the sun.")
print(result)
```

API: `analyze_text, coleman_liau_index, count_letters, interpret_coleman_liau, count_syllables`.

## Demo

```bash
python coleman_liau_analyzer/demo.py
```

Compares a simple passage against a dense academic-style passage.

## Tests

```bash
python -m pytest tests/test_coleman_liau_analyzer.py -v
```
