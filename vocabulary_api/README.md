# vocabulary_api

Vocabulary trainer API: words with translations and SM-2 spaced-repetition
scheduling. Flask + stdlib only, in-memory storage (fresh on every
`create_app()` call).

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| POST | `/words` | Add a word `{"word", "translation", "language"?, "example"?}` — 201, 409 if the word already exists in that language |
| GET | `/words` | List words; `?language=` and `?due=true` filters |
| GET | `/words/due` | Words due for review (next review today or earlier), earliest first |
| GET | `/words/<id>` | Fetch one word — 404 if unknown |
| PUT | `/words/<id>` | Update translation / example / language |
| DELETE | `/words/<id>` | Delete a word |
| POST | `/words/<id>/review` | Record a review `{"quality": 0-5}` — 400 for out-of-range quality |
| GET | `/stats` | Total, due, reviewed and mastered word counts |

SM-2 scheduling: a correct review (quality >= 3) sets the interval to
1 day, then 6 days, then interval x ease factor; a failed review resets
repetitions to 0 and the interval to 1 day. Ease factor starts at 2.5,
never drops below 1.3, and `next_review` is today + interval days.
A word is "mastered" at 3+ successful repetitions in a row.

## How to run

```bash
python vocabulary_api/demo.py
python -m pytest tests/test_vocabulary_api.py -q
```

## Example output

```
Added word #1: serendipity -> a pleasant surprise (ease 2.5, next review 2026-11-29)
Added word #2: hola -> hello (ease 2.5, next review 2026-11-29)
Added word #3: meraki -> doing something with soul (ease 2.5, next review 2026-11-29)
Reviewed 'serendipity' quality 5: repetitions 1, interval 1 day, next review 2026-11-30
Reviewed 'serendipity' quality 5 again: repetitions 2, interval 6 days, ease 2.7
Reviewed 'hola' quality 2: repetitions reset to 0, interval 1 day, ease 2.18
Due for review now: 1 words (meraki)
Stats: 3 words, 1 due, 2 reviewed, 0 mastered
```

15 tests, all passing.
