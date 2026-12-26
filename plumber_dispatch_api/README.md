# Plumber Dispatch API

A tiny REST plumber-dispatch API built with Flask. Jobs live in an
in-memory store (fresh on every app start).

## Why

Dispatch is about people and slots: a small roster of plumbers, each
holding at most one job per date+time. Every issue type (leak, blockage,
boiler repair, bathroom install, tap replacement) quotes a call-out fee
plus an hourly rate over the estimated hours, and priority multiplies
the quote — urgent ×1.5, emergency ×2. Revenue counts completed jobs
only, broken down per plumber.

## Usage

```bash
pip install flask
python plumber_dispatch_api/demo.py
```

The demo dispatches Imran to an emergency leak estimated at 2 hours
((2000 + 2×2500) × 2 = 14000), shows him double-booked at the same slot
rejected 409 while Shahid takes that job instead, completes the leak
and reports revenue. Headline output:

```
Job 1: leak for Usman Wajid, Imran dispatched, emergency, price 14000.0
```

To run for real: `flask --app "plumber_dispatch_api.plumber_dispatch_api:create_app" run`

## API

| Method | Route | Description |
| ------ | ----- | ----------- |
| GET | `/rates` | Call-out fee and hourly rate per issue, priority multipliers, roster |
| POST | `/jobs` | `{"customer_name", "address", "issue", "plumber", "date", "time", "estimated_hours"?, "priority"?}` — plumber busy → 409 |
| GET | `/jobs` / `/jobs/<id>` | List (optional `?status=`, `?issue=`, `?plumber=`, `?priority=`, `?date=`) / fetch |
| POST | `/jobs/<id>/complete` | Dispatched → completed |
| POST | `/jobs/<id>/cancel` | Dispatched → cancelled, frees the plumber's slot |
| GET | `/revenue` | Completed count, total revenue, emergency jobs, revenue by plumber |

Validation errors return `400` with `{"error": "..."}`; unknown ids
`404`; slot clashes and illegal status changes `409`.

## Run tests

```bash
python -m pytest tests/test_plumber_dispatch_api.py -v
```
