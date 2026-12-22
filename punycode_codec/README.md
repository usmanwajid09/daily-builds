# punycode_codec

RFC 3492 punycode (Bootstring) from scratch, for a single DNS label.
ASCII characters are copied verbatim, a `-` delimiter appended, and
the non-ASCII characters encoded as variable-length base-36 numbers
(code-point delta + insertion position) with an adaptive bias.
IDNA's `xn--` prefix marks the result as encoded.

## Usage

```python
from punycode_codec.punycode_codec import encode, decode, encode_raw

encode("münchen")       # 'xn--mnchen-3ya'
encode("日本語")         # 'xn--wgv71a119e'
encode("example")       # 'example' (pure ASCII passes through)
decode("xn--bcher-kva") # 'bücher'
encode_raw("bücher")    # 'bcher-kva' (no prefix)
```

Empty labels, dotted names, whitespace/control characters, encoded
forms over 63 characters, truncated/invalid digit sequences, and
values decoding to invalid code points raise `ValueError`.
Standard library only; does not wrap the `punycode`/`idna` codecs.

## Demo

```bash
python punycode_codec/demo.py
```

## Tests

```bash
python -m pytest tests/test_punycode_codec.py -q
```
