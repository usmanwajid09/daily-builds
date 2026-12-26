# Paddleboard Rental API

A tiny REST paddleboard-hire API built with Flask. Rentals live in an
in-memory store (fresh on every app start).

## Why

A hire shop's real constraint is the fleet: each board type
(inflatable/hard/yoga/race) has an hourly rate and a fixed number of
boards, so bookings in the same date+time slot cannot reserve more than
exist. A refundable deposit per board is quoted separately and never
counted as revenue; revenue counts completed rentals only.

## Usage

```bash
pip install flask
python paddleboard_api/demo.py
```

The demo hires 3 inflatable boards for 2 hours (3 × 2 × 800 = 4800),
shows a 4-board request rejected 409 (fleet of 6), completes the rental
and reports revenue. Headline output:

```
Rental 1: 3x inflatable for 2h, price 4800, deposit 15000
```

To run for real: `flask --app "paddleboard_api.paddleboard_api:create_app" run`

## API

| Method | Route | Description |
| ------ | ----- | ----------- |
| GET | `/rates` | Hourly rate and fleet size per board type, deposit, max hours |
| POST | `/rentals` | `{"customer_name", "board_type", "date", "time", "hours"?, "quantity"?}` — over fleet → 409 |
| GET | `/rentals` / `/rentals/<id>` | List (optional `?status=`, `?board_type=`, `?date=`) / fetch |
| GET | `/availability?board_type=&date=&time=` | Boards of that type left in the slot |
| POST | `/rentals/<id>/complete` | Booked → completed |
| POST | `/rentals/<id>/cancel` | Booked → cancelled, frees the boards |
| GET | `/revenue` | Completed count, total revenue, boards hired |

Validation errors return `400` with `{"error": "..."}`; unknown ids
`404`; fleet overruns and illegal status changes `409`.

## Run tests

```bash
python -m pytest tests/test_paddleboard_api.py -v
```
