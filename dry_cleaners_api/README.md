# Dry Cleaners API

A tiny REST dry-cleaners API built with Flask. Orders live in an
in-memory store (fresh on every app start).

## Why

A dry cleaner's counter is a price list plus a rail of garments: each
garment type has a fixed price, a drop-off totals its garments, the order
moves through received → cleaning → ready → collected, and anything still
uncollected past its due date is overdue and needs chasing.

## Usage

```bash
pip install flask
python dry_cleaners_api/demo.py
```

The demo drops off a suit + 3 shirts (total 2100), flags a coat left past
its due date as overdue, advances the first order to collected and
reports revenue. Headline output:

```
Order 1: 4 garments, total 2100 (status received, due 2026-12-14)
```

To run for real: `flask --app "dry_cleaners_api.dry_cleaners_api:create_app" run`

## API

| Method | Route | Description |
| ------ | ----- | ----------- |
| GET | `/prices` | Fixed price per garment type |
| POST | `/orders` | `{"customer_name", "garments": [{"type", "quantity"}], "drop_off_date"?, "due_date"?}` |
| GET | `/orders` / `/orders/<id>` | List (optional `?status=X`) / fetch orders |
| GET | `/orders/overdue?today=YYYY-MM-DD` | Uncollected orders past due (today defaults to the real date) |
| POST | `/orders/<id>/advance` | received → cleaning → ready → collected |
| POST | `/orders/<id>/cancel` | Cancel a received order only |
| GET | `/revenue` | Collected order count and total revenue |

Validation errors return `400` with `{"error": "..."}`; unknown ids
`404`; illegal status changes `409`.

## Run tests

```bash
python -m pytest tests/test_dry_cleaners_api.py -v
```
