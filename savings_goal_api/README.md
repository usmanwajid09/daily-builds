# savings_goal_api

A small Flask REST API for tracking savings goals: create a goal with a
target amount and a deadline, deposit or withdraw money, and see progress
as a percentage plus an on-track flag. Goals are listed sorted by deadline.
A goal is on track when the fraction saved is at least the fraction of the
saving period (creation to deadline) that has elapsed.

All data lives in memory — nothing is written to disk — and every response
is JSON.

## Endpoints

| Method | Path | Description |
| ------ | ---- | ----------- |
| POST | `/goals` | Create a goal: `{"name", "target", "deadline": "YYYY-MM-DD"}` |
| GET | `/goals` | List goals sorted by deadline, with progress and on-track flag |
| GET | `/goals/<id>` | One goal |
| POST | `/goals/<id>/deposit` | Add money: `{"amount"}` |
| POST | `/goals/<id>/withdraw` | Take money out: `{"amount"}` |
| DELETE | `/goals/<id>` | Remove a goal |
| GET | `/goals/summary` | Totals: goals, target, saved, overall progress, on-track count |

Errors: `400` for bad input (non-positive target/amount, bad or past
deadline, withdrawing more than saved), `404` for a missing goal.

## How to run

```bash
python savings_goal_api/demo.py
```

Or start the API yourself:

```python
from savings_goal_api.app import create_app
app = create_app()
app.run(port=5000)
```

## Example output

```
Created 3 goals:
  - New laptop: target 150000, deadline 2027-06-30
  - Emergency fund: target 50000, deadline 2027-03-31
  - Japan trip: target 300000, deadline 2027-12-31
Deposited 60000 to New laptop, 50000 to Emergency fund,
45000 to Japan trip, then withdrew 5000 from Japan trip.

Goals sorted by deadline:
  - Emergency fund: saved 50000.0/50000 (100.0%), remaining 0.0, on_track=True, complete=True
  - New laptop: saved 60000.0/150000 (40.0%), remaining 90000.0, on_track=True, complete=False
  - Japan trip: saved 40000.0/300000 (13.3%), remaining 260000.0, on_track=True, complete=False

Summary: 3 goals, total saved 150000.0 of 500000 (30.0%), 3 on track, 1 complete.
```

## Tests

```bash
python -m pytest tests/test_savings_goal_api.py -q
```

13 tests: creation, validation errors, deadline sorting, deposits,
withdrawals (including overdraw rejection), completion at target,
summary totals, delete, and 404s.
