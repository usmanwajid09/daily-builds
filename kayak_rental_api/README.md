# Kayak Rental API

A tiny REST kayak-hire API built with Flask. Rentals live in an
in-memory store (fresh on every app start).

## Why

Kayaks differ by seats, not just price: a tandem carries two, a single
or fishing kayak one, so participants are checked against
seats × quantity. Each type also has a fleet size capping a date+time
slot, and a guide adds 30% to the hire price. Revenue counts completed
(returned) rentals only.

## Usage

```bash
pip install flask
python kayak_rental_api/demo.py
```

The demo hires 2 guided tandems for 3 hours (2 × 3 × 1400 × 1.3 =
10920), shows two people in a single kayak rejected 400 and a fleet
overrun rejected 409, returns the kayaks and reports revenue. Headline
output:

```
Rental 1: 2x tandem, 4 people, guided=True, price 10920.0
```

To run for real: `flask --app "kayak_rental_api.kayak_rental_api:create_app" run`

## API

| Method | Route | Description |
| ------ | ----- | ----------- |
| GET | `/rates` | Hourly rate, fleet and seats per kayak type, guided surcharge |
| POST | `/rentals` | `{"customer_name", "kayak_type", "date", "time", "hours"?, "quantity"?, "participants"?, "guided"?}` — over fleet → 409 |
| GET | `/rentals` / `/rentals/<id>` | List (optional `?status=`, `?kayak_type=`, `?date=`, `?guided=true/false`) / fetch |
| POST | `/rentals/<id>/complete` | Booked → completed (returned) |
| POST | `/rentals/<id>/cancel` | Booked → cancelled, frees the kayaks |
| GET | `/revenue` | Completed count, total revenue, guided tours, participants |

Validation errors return `400` with `{"error": "..."}`; unknown ids
`404`; fleet overruns and illegal status changes `409`.

## Run tests

```bash
python -m pytest tests/test_kayak_rental_api.py -v
```
