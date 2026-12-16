# linsear_write_analyzer

Linsear Write readability: grade level from 100-word samples where easy
words (<= 2 syllables) score 1 point and hard words (>= 3 syllables) score 3.

Formula per sample: `raw = (easy + 3*hard) / sentences`;
`grade = raw/2` if `raw > 20`, else `grade = (raw - 2)/2`.
Samples are built from whole sentences up to at least 100 words (a shorter
final sample, or a text under 100 words, is used as-is) and their grades
are averaged. Syllables use a vowel-group heuristic.

Standard library only (`re`, `math`). Empty text, text with no words, and
non-string input raise `ValueError` with a clear message.

## Usage

```python
from linsear_write_analyzer.linsear_write_analyzer import analyze_text

result = analyze_text("The cat sat on the mat. The dog ran in the sun.")
print(result["grade_level"], result["interpretation"])
```

API: `analyze_text, linsear_write_score, linsear_write_from_counts,
count_easy_hard, is_hard_word, make_samples, interpret_linsear_write,
count_syllables, tokenize_words, split_sentences, SAMPLE_WORDS`.

## Demo

```bash
python linsear_write_analyzer/demo.py
```

Compares a simple passage against a dense academic-style passage.

## Tests

```bash
python -m pytest tests/test_linsear_write_analyzer.py -v
```
