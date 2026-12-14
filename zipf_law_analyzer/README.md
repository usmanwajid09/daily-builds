# zipf_law_analyzer

Checks how well a text follows Zipf's law: a word's frequency is roughly
inversely proportional to its rank, `f(r) = C / r**s`, with exponent `s`
near 1 for natural language.

## How it works

Words are counted and ranked by frequency (ties broken alphabetically for
determinism). A least-squares line through `(log rank, log frequency)`
gives the slope (`-s`), the constant `C = exp(intercept)`, and R².
`analyze_zipf` also reports the hapax ratio (fraction of distinct words
occurring once) and a rank table with observed vs expected frequencies.

## Usage

```python
from zipf_law_analyzer.zipf_law_analyzer import analyze_zipf, fit_zipf

result = analyze_zipf("the cat sat on the mat and the cat slept")
result["exponent"]     # Zipf exponent s
result["r_squared"]    # goodness of the log-log fit
result["hapax_ratio"]  # share of words seen once
result["table"]        # top words: rank, frequency, expected_frequency

fit_zipf("a a a b b c")  # slope / exponent / intercept / constant / r_squared
```

Input may be a string or a pre-tokenized list of tokens.

## Run

```bash
python zipf_law_analyzer/demo.py
python -m pytest tests/test_zipf_law_analyzer.py -q
```
