# Window Cleaning API

A tiny REST window-cleaning API built with Flask. Bookings live in an
in-memory store (fresh on every app start).

## Why

A window cleaner's round is priced by the property, not the hour: a base
rate by size (small/medium/large/commercial), 100 per window beyond the
first ten, and 15% off for recurring customers. One crew means one
booking per date+time slot, and completing a recurring booking
automatically schedules the next visit four weeks later if that slot is
free. Revenue counts completed bookings only.

## Usage

```bash
pip install flask
python window_cleaning_api/demo.py
```

The demo books a recurring medium property with 16 windows
((5000 + 6×100) × 0.85 = 4760), shows the same slot rejected 409,
completes it and auto-rebooks four weeks later. Headline output:

```
Booking 1: medium, 16 windows, recurring=True, price 4760.0
```

To run for real: `flask --app "window_cleaning_api.window_cleaning_api:create_app" run`

## API

| Method | Route | Description |
| ------ | ----- | ----------- |
| GET | `/prices` | Base price per property size, extra-window price, recurring discount |
| POST | `/bookings` | `{"customer_name", "address", "property_size", "date", "time", "windows"?, "recurring"?}` — taken slot → 409 |
| GET | `/bookings` / `/bookings/<id>` | List (optional `?status=`, `?recurring=true/false`) / fetch |
| POST | `/bookings/<id>/reschedule` | `{"date", "time"}` for a booked visit; taken slot → 409 |
| POST | `/bookings/<id>/complete` | Booked → completed; recurring visits auto-rebook +28 days (`next_booking_id`) |
| POST | `/bookings/<id>/cancel` | Booked → cancelled, frees the slot |
| GET | `/revenue` | Completed count, total revenue, recurring customer count |

Validation errors return `400` with `{"error": "..."}`; unknown ids
`404`; slot clashes and illegal status changes `409`.

## Run tests

```bash
python -m pytest tests/test_window_cleaning_api.py -v
```
