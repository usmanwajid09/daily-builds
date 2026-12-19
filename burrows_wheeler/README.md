# burrows_wheeler

Burrows-Wheeler transform (BWT) and its inverse. Standard library
only.

## How it works

Append a sentinel (`$` by default, must not occur in the text), sort
all rotations of the result, and emit the last column of that matrix:
`banana` → `annb$aa`. Equal characters cluster into runs, which is
why bzip2 applies the BWT before move-to-front and Huffman coding.
The transform is exactly invertible from the last column alone:
repeatedly prepending it and re-sorting rebuilds the rotation matrix,
and the row ending in the sentinel is the original text.

## Usage

```python
from burrows_wheeler.burrows_wheeler import bwt, inverse_bwt, analyze

bwt("banana")            # 'annb$aa'
inverse_bwt("annb$aa")   # 'banana'
analyze("banana")["runs_after"]  # 5
```

Empty text, text containing the sentinel, a multi-character sentinel,
and transformed strings without exactly one sentinel raise
`ValueError`.

## Demo

```bash
python burrows_wheeler/demo.py
```

## Limitations

The naive rotation-matrix construction is O(n²) in time and memory —
fine for teaching and short strings, not a bzip2 replacement (which
uses a suffix array instead).

## Tests

```bash
python -m pytest tests/test_burrows_wheeler.py -q
```
