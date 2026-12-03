# Huffman Coding

Huffman coding from scratch: builds an optimal prefix-free binary code
from character frequencies, encodes text to a bit string, decodes it
back, and reports compression statistics (compression ratio, average
code length, and Shannon entropy).

## How it works

1. Count how often each character appears in the text.
2. Build a binary tree with a min-heap: repeatedly merge the two
   least-frequent nodes until one tree remains.
3. Walk the tree to assign codes — left edge = `0`, right edge = `1`.
   Frequent characters end up near the root with short codes.
4. Encode by replacing each character with its code; decode by walking
   the tree one bit at a time.

The average code length is always >= the entropy (Shannon's source
coding theorem), and Huffman coding gets close to that bound.

## Run

```bash
python huffman_coding/demo.py
python -m pytest tests/test_huffman_coding.py
```

## Example output

```
Sample text (130 chars): 'the quick brown fox jumps over the lazy dog. the quick brown fox jumps over the lazy dog. pack my box with five dozen liquor jugs.'
Distinct characters: 28
Huffman codes (top 8 by frequency):
  ' ' (x25) -> 01
  'o' (x11) -> 1100
  'e' (x8) -> 1001
  'u' (x6) -> 11010
  't' (x5) -> 10111
  'h' (x5) -> 10100
  'i' (x5) -> 10101
  'r' (x5) -> 10110
Original size: 1040 bits (130 chars x 8)
Compressed size: 586 bits
Compression ratio: 0.563 (saved 43.7%)
Average code length: 4.508 bits/symbol
Entropy: 4.444 bits/symbol
Round-trip exact: True
Compressed < original: True
Average code length >= entropy: True
```

## API

- `build_frequency_table(text)` — `{char: count}` dict
- `build_tree(freq_table)` — root `HuffmanNode`
- `build_codes(root)` — `{char: bitstring}` dict
- `encode(text, codes=None)` — `(bitstring, codes)`
- `decode(bitstring, root)` — original text
- `entropy(freq_table)`, `average_code_length(codes, freq_table)`,
  `compression_ratio(text, bits)`, `compress(text)` — one-shot helper
  returning tree, codes, bits and all stats

Empty text, non-string input, non-binary bit strings and truncated
bit strings raise `ValueError`/`TypeError` with a clear message.
