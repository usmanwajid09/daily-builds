# MinHash Duplicate Detector

Finds near-duplicate documents using **MinHash signatures** and
**LSH banding**:

1. Each document is shingled into word 5-grams.
2. Each shingle set is hashed into a 64-value MinHash signature
   (MD5-based hash family, deterministic — no random seed needed).
3. Signatures are indexed into 16 LSH bands, so only documents sharing
   a band bucket are ever compared (candidate pairs).
4. The fraction of equal signature entries estimates the Jaccard
   similarity of the shingle sets; `find_duplicates()` returns pairs
   above a threshold with both the estimated and the exact Jaccard.

Pure Python, no extra dependencies.

## How to run

```bash
python minhash_duplicate_detector/demo.py
```

## Example output

```
Documents indexed: 5
LSH candidate pairs: [('doc_a', 'doc_b'), ('doc_a', 'doc_c'), ('doc_b', 'doc_c')]

Near-duplicates (threshold 0.5): 3 pair(s)
  doc_a <-> doc_b: estimated Jaccard 0.9531, exact Jaccard 0.9000
  doc_b <-> doc_c: estimated Jaccard 0.6250, exact Jaccard 0.6087
  doc_a <-> doc_c: estimated Jaccard 0.6094, exact Jaccard 0.6087

Exact Jaccard doc_a vs doc_d (unrelated): 0.0000
Estimated Jaccard doc_a vs doc_b: 0.9531
```

## Tests

```bash
python -m pytest tests/test_minhash_duplicate_detector.py
```

14 tests, all passing.
