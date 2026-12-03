# Palindrome Finder

Finds palindromes in text: the longest palindromic substring, all
palindromic substrings of a minimum length, and a check for
palindrome sentences that ignores case, spaces and punctuation.

## How it works

The substring search uses expand-around-centre: every position is
treated as a centre (a single character, and the gap between two
characters), and the window is expanded while the ends match. This
is O(n^2) time with O(1) extra space. On ties, the first (leftmost)
longest palindrome wins. Sentence checking strips all non-alphanumeric
characters, lowercases, and compares with the reversed string.

## Run

```bash
python palindrome_finder/demo.py
python -m pytest tests/test_palindrome_finder.py
```

## Example output

```
Longest palindrome in 'babad': 'bab' (length 3)
Longest palindrome in 'racecar': 'racecar' (length 7)
Longest palindrome in 'forgeeksskeegfor': 'geeksskeeg' (length 10)
Longest palindrome in 'abacdfgdcaba': 'aba' (length 3)
All palindromic substrings (len >= 3) of 'babad': ['aba', 'bab']
Count in 'ababa': 3 (min length 3)
Palindrome sentence 'A man, a plan, a canal: Panama': True
Palindrome sentence 'Was it a car or a cat I saw?': True
Palindrome sentence 'Hello world': False
```

## API

- `longest_palindromic_substring(text)` — longest palindrome (first on ties)
- `all_palindromic_substrings(text, min_length=3)` — distinct
  palindromes, longest first, then alphabetical
- `count_palindromic_substrings(text, min_length=3)`
- `is_palindrome_sentence(text)` — case/punctuation-insensitive check

Empty text, non-string input and a sentence with no letters or digits
raise `ValueError`/`TypeError` with a clear message.
