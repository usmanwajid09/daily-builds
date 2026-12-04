# date_parser

A natural-language date parser, implemented from scratch using only
the standard library. It turns expressions like `tomorrow`,
`next Friday`, `in 3 days` or `25 Dec 2026` into a
`datetime.date`, relative to a reference date (today by default).

## Supported forms

| Form | Example | Meaning (ref = Fri 4 Dec 2026) |
| --- | --- | --- |
| relative words | `today`, `tomorrow`, `yesterday` | 4, 5, 3 Dec 2026 |
| offsets | `in 3 days`, `in 2 weeks`, `in 1 month`, `3 days ago` | 7 Dec, 18 Dec, 4 Jan, 1 Dec |
| weekdays | `next Friday`, `last Monday`, `this Wednesday` | 11 Dec, 30 Nov, 9 Dec |
| month steps | `next month`, `last month` | 4 Jan, 4 Nov |
| absolute | `2026-12-25`, `25 Dec 2026`, `Dec 25, 2026`, `25/12/2026` | 25 Dec 2026 |

Rules: `next <weekday>` is the next occurrence strictly after the
reference date; `last <weekday>` the most recent one strictly before
it; `this <weekday>` the upcoming one on or after it. Month shifts
clamp the day (31 Jan + 1 month -> 28 Feb). Slash dates are day-first
(`25/12/2026`).

## Usage

```python
from datetime import date
from date_parser.parser import parse_date

parse_date("tomorrow", reference=date(2026, 12, 4))   # date(2026, 12, 5)
parse_date("next Friday", reference=date(2026, 12, 4))  # date(2026, 12, 11)
parse_date("2026-12-25")   # date(2026, 12, 25)  (reference = today)
parse_date("not a date")   # raises ValueError
```

Unparseable or invalid input (e.g. `2026-02-30`) raises `ValueError`
with the input named; a non-string raises `TypeError`.

## Demo

```bash
python date_parser/demo.py
```

Example output:

```
Reference date: 2026-12-04 (Friday)

  'today'            -> 2026-12-04 (Friday)
  'tomorrow'         -> 2026-12-05 (Saturday)
  'yesterday'        -> 2026-12-03 (Thursday)
  'in 3 days'        -> 2026-12-07 (Monday)
  'in 2 weeks'       -> 2026-12-18 (Friday)
  'in 1 month'       -> 2027-01-04 (Monday)
  '3 days ago'       -> 2026-12-01 (Tuesday)
  'next Friday'      -> 2026-12-11 (Friday)
  'last Monday'      -> 2026-11-30 (Monday)
  'this Wednesday'   -> 2026-12-09 (Wednesday)
  'next month'       -> 2027-01-04 (Monday)
  '2026-12-25'       -> 2026-12-25 (Friday)
  '25 Dec 2026'      -> 2026-12-25 (Friday)
  'Dec 25, 2026'     -> 2026-12-25 (Friday)
  '25/12/2026'       -> 2026-12-25 (Friday)
  'not a date'       -> error: could not parse date: 'not a date'
```

## Tests

```bash
python -m pytest tests/test_date_parser.py -v
```
