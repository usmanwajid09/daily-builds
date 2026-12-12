# Cobbler API

A tiny REST shoe-repair API built with Flask. Jobs live in an in-memory
store (fresh on every app start).

## Why

A cobbler's bench is quotes plus a queue: each repair type has a base
price, a job's quote is `base * pairs` plus 50% if it is a rush job,
extra work found once the shoe is opened can be added to the quote with a
reason, and jobs move through received → in_progress → ready → collected.
Revenue counts collected jobs only — a finished shoe nobody picks up is
not money yet.

## Usage

```bash
pip install flask
python cobbler_api/demo.py
```

The demo quotes a rush resole (2500 × 1.5 = 3750), adds a 600 extra
charge, advances the job to collected and reports revenue of 4350.
Headline output:

```
Job 1: resole (rush=True) quote 3750.0 (status received)
```

To run for real: `flask --app "cobbler_api.cobbler_api:create_app" run`

## API

| Method | Route | Description |
| ------ | ----- | ----------- |
| GET | `/prices` | Base price per repair type |
| POST | `/jobs` | `{"customer_name", "shoe_description", "repair_type", "pairs"?, "rush"?}` → quote |
| GET | `/jobs` / `/jobs/<id>` | List (optional `?status=X`) / fetch jobs |
| POST | `/jobs/<id>/extra-charge` | `{"amount": >0, "reason"}` adds to the quote (collected/cancelled → 409) |
| POST | `/jobs/<id>/advance` | received → in_progress → ready → collected |
| POST | `/jobs/<id>/cancel` | Cancel a received job only |
| GET | `/revenue` | Collected job count and total revenue |

Validation errors return `400` with `{"error": "..."}`; unknown ids
`404`; illegal status changes `409`.

## Run tests

```bash
python -m pytest tests/test_cobbler_api.py -v
```
