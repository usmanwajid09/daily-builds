# simhash_duplicate_detector

SimHash fingerprints (default 64-bit, SHA-1 token hashes weighted by
frequency) with Hamming distance and a `DuplicateDetector` index for
near-duplicate search over documents. Stdlib only.

## Usage

```python
from simhash_duplicate_detector.simhash import DuplicateDetector, simhash, hamming_distance

fp = simhash("the city council approved the budget")
detector = DuplicateDetector([("a", "some document text here"),
                              ("b", "some document text here!")],
                             max_distance=3)
detector.duplicate_pairs()   # [('a', 'b', 0)]
detector.query("some document text here")
```

Empty/tokenless text, out-of-range `bits` (8-128) or thresholds, and
out-of-range fingerprints raise `ValueError`/`TypeError`.

## Demo

```bash
python simhash_duplicate_detector/demo.py
```

Prints fingerprints for 4 documents and the near-duplicate pair
(two versions of a news story differing by one word).

## Tests

```bash
python -m pytest tests/test_simhash_duplicate_detector.py -q
```
