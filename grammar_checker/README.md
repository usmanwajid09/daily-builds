# Grammar Checker

A rule-based grammar checker for English text. It detects six common
error types and returns a list of issues, each with the rule name,
character position, a message and a suggested fix:

- **double-word** — a repeated word (`the the`)
- **subject-verb agreement** — `he/she/it` + plural verb (`he have`),
  `I/we/they/you` + singular verb (`they is`)
- **missing article** — singular countable noun with no article
  after a verb (`I saw dog`)
- **repeated punctuation** — `!!`, `,,`, `..` (a `...` ellipsis is allowed)
- **double space** — two or more spaces in a row
- **capitalisation** — lowercase letter after a sentence-ending period

## How it works

Each rule is a regular-expression scan over the text; issues are
collected from all six rules and sorted by position. The checker is
deliberately conservative (a small verb/noun list for the agreement
and article rules) so clean text reports zero issues.

## Run

```bash
python grammar_checker/demo.py
python -m pytest tests/test_grammar_checker.py
```

## Example output

```
Text with planted errors:
  he have a cat.  I saw dog in the park!! the the dog ran fast. she go to school every day. it was sunny. the birds sang.
Issues found: 9
  [pos 0] subject-verb agreement: 'he' does not agree with the verb 'have'. Suggestion: Use the third-person singular form of 'have' (e.g. has).
  [pos 14] double space: 2 spaces in a row. Suggestion: Use a single space.
  [pos 22] missing article: Singular countable noun 'dog' has no article. Suggestion: Write 'a dog' or 'the dog'.
  [pos 37] repeated punctuation: Repeated punctuation '!!'. Suggestion: Use a single '!'.
  [pos 40] double-word: Repeated word 'the'. Suggestion: Use 'the' once.
  [pos 62] capitalisation: Sentence starts with lowercase 's'. Suggestion: Capitalise 'S'.
  [pos 62] subject-verb agreement: 'she' does not agree with the verb 'go'. Suggestion: Use the third-person singular form of 'go' (e.g. goes).
  [pos 90] capitalisation: Sentence starts with lowercase 'i'. Suggestion: Capitalise 'I'.
  [pos 104] capitalisation: Sentence starts with lowercase 't'. Suggestion: Capitalise 'T'.

Clean text:
  He has a cat. I saw the dog in the park. The dog ran fast. She goes to school every day. It was sunny. The birds sang.
Issues found in clean text: 0
```

## API

- `check_text(text)` — list of issue dicts (`rule`, `position`,
  `message`, `suggestion`), sorted by position; `[]` for clean text
- `count_issues(text)` — number of issues found

Empty or non-string input raises `ValueError`/`TypeError` with a
clear message.
