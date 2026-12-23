# msgpack_codec

MessagePack encoder/decoder from scratch: fixint, uint/int 8-64,
float32/64 (encoded as float64), fixstr/str8/16/32, bin8/16/32,
fixarray/array16/32, fixmap/map16/32, nil/true/false. Integers use
the smallest representation that fits.

## Usage

```python
from msgpack_codec.msgpack_codec import encode, decode

encode({"compact": True, "schema": 0}).hex()  # '82a7636f6d70616374c3a6736368656d6100'
decode(bytes.fromhex("93010203"))             # [1, 2, 3]
```

Truncated input, trailing bytes, the never-used `0xc1` byte,
extension types, invalid UTF-8 and duplicate map keys raise
`ValueError`. Standard library only.

## Demo

```bash
python msgpack_codec/demo.py
```

## Tests

```bash
python -m pytest tests/test_msgpack_codec.py -q
```
