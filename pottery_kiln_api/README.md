# Pottery Kiln API

A tiny REST kiln-booking API built with Flask. Bookings live in an
in-memory store (fresh on every app start).

## Why

A studio kiln fires once a day and everything in it shares one firing
profile, so all bookings for a date must be the same type
(bisque/glaze/raku) and together fit the kiln's six shelves. Customers
book by the shelf at a per-type price; piece counts are capped per
shelf for the loading plan. Revenue counts completed firings only.

## Usage

```bash
pip install flask
python pottery_kiln_api/demo.py
```

The demo books 3 glaze shelves (3 × 2000 = 6000), shows a bisque
booking the same day rejected 409, prints the day's schedule, completes
the firing and reports revenue. Headline output:

```
Firing 1: glaze, 3 shelves, 20 pieces, price 6000
```

To run for real: `flask --app "pottery_kiln_api.pottery_kiln_api:create_app" run`

## API

| Method | Route | Description |
| ------ | ----- | ----------- |
| GET | `/prices` | Price per shelf by firing type, kiln shelves, pieces cap |
| POST | `/firings` | `{"customer_name", "firing_type", "date", "shelves"?, "pieces"?}` — type clash or full kiln → 409 |
| GET | `/firings` / `/firings/<id>` | List (optional `?status=`, `?firing_type=`, `?date=`) / fetch |
| GET | `/schedule/<date>` | Firing type, shelves used/free and booking count for a day |
| POST | `/firings/<id>/complete` | Booked → completed |
| POST | `/firings/<id>/cancel` | Booked → cancelled, frees the shelves |
| GET | `/revenue` | Completed count, total revenue, shelves fired, revenue by type |

Validation errors return `400` with `{"error": "..."}`; unknown ids
`404`; kiln clashes and illegal status changes `409`.

## Run tests

```bash
python -m pytest tests/test_pottery_kiln_api.py -v
```
