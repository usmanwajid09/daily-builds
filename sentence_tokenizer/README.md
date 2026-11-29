# sentence_tokenizer

Sentence segmentation with abbreviation, decimal, ellipsis and
quote handling. Returns sentences and their character spans into the
original text. Standard library only.

## What it does

- Splits on `.`, `!`, `?` only when the next sentence really starts
  (uppercase letter, digit, or opening quote + uppercase).
- **Abbreviations** do not end a sentence: `Dr.`, `Mr.`, `Jan.`,
  `a.m.`, `p.m.`, `e.g.`, `i.e.`, `etc.`, and more.
- **Initialisms** stay intact: `U.S.A.`, `Ph.D.`.
- **Decimals** stay intact: `12.50`, `3.45`.
- **Ellipsis** mid-sentence (`Wait... did you see that?`) stays one
  sentence; ellipsis at a sentence end splits.
- **Quoted speech** — the closing quote belongs to the sentence it
  ends (`He said, "Meet me at noon."`).
- `tokenize_with_spans` returns `(sentence, start, end)` triples;
  every span slices back to its sentence in the original text.

Bad input raises clear errors: `ValueError` for empty or
whitespace-only text, `TypeError` for non-strings.

## How to run

```bash
python sentence_tokenizer/demo.py
python -m pytest tests/test_sentence_tokenizer.py -q
```

## Example output

```
Input: 175 chars, 5 sentences
1. Dr. Smith arrived at 9.30 a.m. on Jan. 5.
2. He said, "Meet me at 3.45 p.m." The price is $12.50, e.g. for two tickets.
3. The U.S.A. team won!
4. Wait... did you see that?
5. Yes, I did.

Spans (sentence, start, end):
  (0, 41) 'Dr. Smith arrived at 9.30 a.m. on Jan. 5.'
  (42, 116) 'He said, "Meet me at 3.45 p.m." The price is $12.50, e.g. for two tickets.'
  (117, 137) 'The U.S.A. team won!'
  (138, 163) 'Wait... did you see that?'
  (164, 175) 'Yes, I did.'

Span check passed: every span slices back to its sentence.
```
