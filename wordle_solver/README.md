# Wordle Solver

A Wordle constraint solver built from scratch, standard library only.
Given a guess and its feedback it narrows down the possible answers, and
it picks the next guess that maximises information (minimises the expected
number of candidates left after the feedback).

## What it does

- **Feedback computation** — `compute_feedback(guess, target)` returns a
  5-character string: `g` = green (right letter, right place), `y` = yellow
  (letter in the word, wrong place), `x` = grey (letter not in the word).
  Duplicate letters follow real Wordle rules: greens are matched first,
  then yellows are matched against the target letters still unmatched, so a
  guess can never earn more yellows/greens for a letter than the target
  actually contains. (`b` is accepted as an alias for `x` in feedback input.)
- **Candidate filtering** — `filter_candidates(candidates, guess, feedback)`
  keeps only the words that would produce that exact feedback for that guess.
- **Next-guess suggestion** — `suggest_next(candidates)` scores every word in
  the list by grouping the remaining candidates by the feedback it would
  produce, and picks the guess with the smallest expected number of
  candidates left. Ties are broken by preferring a word that is itself still
  a possible answer, then by letter-frequency coverage.
- **Full game** — `solve(target)` plays a whole game starting from the fixed
  first guess `crane` and returns the guess history. Every word in the
  built-in list is solved in at most 6 guesses.

## Word list

633 common 5-letter English words, built in (includes `crane`, `arise`,
`slate`, `table`, `house`, `light`, `world`, ...). No external word list
or data file is needed.

## Files

- `solver.py` — the whole solver: word list, feedback, filtering,
  suggestion, `solve()`, and input validation.
- `demo.py` — solves three target words and prints each guess + feedback.
- `__init__.py` — re-exports the public API.
- `../tests/test_wordle_solver.py` — 23 pytest tests.

## How to run

From the repo root (`~/workspace/daily-builds`):

```bash
~/workspace/db-venv/bin/python wordle_solver/demo.py
~/workspace/db-venv/bin/python -m pytest tests/test_wordle_solver.py -q
```

The demo also runs from any directory, e.g. `python /path/to/wordle_solver/demo.py`.

## Example output

```
Word list size: 633 words

Target: house
  crane -> xxxxg
  south -> yggxy
  house -> ggggg
Solved 'house' in 3 guess(es).

Target: light
  crane -> xxxxx
  south -> xxxyy
  flame -> xyxxx
  light -> ggggg
Solved 'light' in 4 guess(es).

Target: world
  crane -> xyxxx
  short -> xxyyx
  forum -> xggxx
  world -> ggggg
Solved 'world' in 4 guess(es).
```

## API quick reference

```python
from wordle_solver.solver import compute_feedback, filter_candidates, suggest_next, solve

compute_feedback("crane", "arise")            # 'xgyxg'
filter_candidates(["crane", "arise"], "crane", "xgyxg")  # ['arise']
suggest_next(["house", "light", "world"])      # a word from the list
solve("house")                                 # ['crane', 'south', 'house']
```

Invalid input raises `ValueError` with a helpful message: words must be
5 lowercase letters a-z, feedback must be 5 characters from `g`/`y`/`x`
(`b` also accepted for grey), and `solve()` requires the target to be in
the word list.
