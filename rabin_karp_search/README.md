# rabin_karp_search

Rabin-Karp rolling-hash substring search (average O(n+m)). Hash matches are
verified character-by-character, so results are exact; failed verifications
are counted as spurious hits.

## Run
```
cd ~/workspace/daily-builds
~/workspace/db-venv/bin/python -m rabin_karp_search.demo
~/workspace/db-venv/bin/python -m pytest tests/test_rabin_karp_search.py -q
```

## API
- `rabin_karp_search(text, pattern, base=256, mod=1000000007)` -> list of start indices (overlaps included)
- `search_with_stats(...)` -> `SearchResult(occurrences, spurious_hits, hash_hits)`
- `multi_pattern_search(text, patterns)` -> `{pattern: [indices]}`
- `RabinKarpSearcher(base, mod)` reusable searcher
