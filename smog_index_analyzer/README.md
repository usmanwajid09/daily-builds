# smog_index_analyzer

SMOG Index Analyzer: SMOG Index from polysyllable (3+ syllable) density. Calibrated on 30 sentences; shorter texts return a score plus a warning flag (reliable=False).

Formula: `SMOG = 1.043 * sqrt(polysyllables * 30 / sentences) + 3.1291.`

Standard library only (`re`, `math`). Empty text, text with no words, and
non-string input raise `ValueError` with a clear message.

## Usage

```python
from smog_index_analyzer.smog_index_analyzer import analyze_text

result = analyze_text("The cat sat on the mat. The dog ran in the sun.")
print(result)
```

API: `analyze_text, smog_index, count_polysyllables, find_polysyllables, interpret_smog, count_syllables`.

## Demo

```bash
python smog_index_analyzer/demo.py
```

Compares a simple passage against a dense academic-style passage.

## Tests

```bash
python -m pytest tests/test_smog_index_analyzer.py -v
```
