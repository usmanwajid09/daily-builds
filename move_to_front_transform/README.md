# move_to_front_transform

Move-to-front transform, the stage between Burrows-Wheeler and
entropy coding in bzip2. Standard library only.

## How it works

Keep an ordered alphabet list; for each symbol output its current
index, then move it to the front. Locally repetitive data becomes
runs of zeros and small indices. Decoding replays the same list
updates from the indices plus the initial alphabet.

## Usage

```python
from move_to_front_transform.move_to_front_transform import mtf_encode, mtf_decode

indices = mtf_encode(b"banana")   # default 256-byte alphabet
mtf_decode(indices)               # b"banana"

from move_to_front_transform.move_to_front_transform import encode_text, decode_text
indices, alphabet = encode_text("banana")
decode_text(indices, alphabet)    # "banana"
```

Symbols outside the alphabet, duplicate alphabet symbols,
out-of-range or non-integer indices raise `ValueError`.

## Demo

```bash
python move_to_front_transform/demo.py
```

## Limitations

The naive list search is O(alphabet) per symbol — fine for byte
alphabets, slow for huge ones (a balanced tree fixes that). MTF
alone does not compress; it reshapes data for an entropy coder.

## Tests

```bash
python -m pytest tests/test_move_to_front_transform.py -q
```
