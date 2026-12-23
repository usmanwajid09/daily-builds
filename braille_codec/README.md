# Braille Codec

Braille grade-1 (uncontracted) encode/decode, from scratch (stdlib only).

A cell is a 3x2 dot grid numbered 1-4 / 2-5 / 3-6. Letters a-j use the
top four dots, k-t add dot 3, u-z (except w) add dots 3 and 6. The
capital sign (dot 6) upper-cases the next letter; the number sign
(dots 3-4-5-6) turns a-j into digits 1-0 until a space, newline or
punctuation mark; a letter sign (dots 5-6) ends number mode early so
"3a" does not read back as "31".

Cells are tuples of dot numbers (`(1, 2, 4)` = "f"), a space is `()`,
a newline is `None`. Supported text: a-z, A-Z, 0-9, space, newline and
`, ; : . ! ? ' -` — anything else raises `ValueError` naming the
character and position.

Also included: Unicode Braille Patterns conversion (U+2800 + one bit
per dot) and `render_ascii`, which draws text as 3-row `o`/`.` dot
patterns.

## Run

```bash
python braille_codec/demo.py
python -m pytest tests/test_braille_codec.py -q
```
