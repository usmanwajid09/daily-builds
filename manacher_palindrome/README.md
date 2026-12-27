# manacher_palindrome

Manacher's algorithm: all palindromic radii in O(n). `d1[i]` counts
odd-length palindromes centred at `i`; `d2[i]` counts even-length ones
centred between `i-1` and `i`.

## Run
```
cd ~/workspace/daily-builds
~/workspace/db-venv/bin/python -m manacher_palindrome.demo
~/workspace/db-venv/bin/python -m pytest tests/test_manacher_palindrome.py -q
```

## API
- `manacher_radii(s)` -> `(d1, d2)`
- `longest_palindromic_substring(s)` -> first longest palindrome
- `count_palindromic_substrings(s)` -> count by occurrence
- `is_palindrome(s)`, `ManacherPalindrome(s)` query wrapper
