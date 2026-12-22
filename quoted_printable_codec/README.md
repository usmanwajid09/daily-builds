# quoted_printable_codec

RFC 2045 quoted-printable from scratch. Printable ASCII (except `=`)
stays literal; everything else becomes `=XX` hex. Space/tab stay
literal mid-line but trailing whitespace is encoded (`=20`/`=09`)
since transports may strip it. Lines are capped at 76 characters
with soft breaks (`=` at end of line, removed by the decoder).
Existing LF/CRLF line breaks are preserved; a lone CR is escaped.

## Usage

```python
from quoted_printable_codec.quoted_printable_codec import encode, decode

encode("café".encode())   # b'caf=C3=A9'
encode(b"a=b")            # b'a=3Db'
decode(b"caf=C3=A9")      # b'caf\xc3\xa9'
```

The decoder is strict: a bare `=` that is neither a soft break nor
two hex digits raises `ValueError`. Standard library only; does not
wrap `quopri`.

## Demo

```bash
python quoted_printable_codec/demo.py
```

## Tests

```bash
python -m pytest tests/test_quoted_printable_codec.py -q
```
