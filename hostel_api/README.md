# Hostel API

A tiny REST hostel API built with Flask. Rooms (with numbered beds) and
bookings live in an in-memory store, fresh on every app start.

## Why

Hostels sell beds, not rooms: each bed is booked for a date range, the
same bed can never be double-booked for overlapping dates, checkout day
is free for the next guest (half-open `[check_in, check_out)` stays),
and occupancy for any date is one query away.

## Usage

```bash
pip install flask
python hostel_api/demo.py
```

The demo creates a 6-bed dorm at 1500/night, books bed 1 for 3 nights
(total 4500), tries an overlapping booking for the same bed (rejected
409), checks the guest in, and prints occupancy. Headline output:

```
Booking 1: bed 1, 3 nights, total 4500.0 (booked)
```

To run for real: `flask --app "hostel_api.app:create_app" run`

## API

| Method | Route | Description |
| ------ | ----- | ----------- |
| POST | `/rooms` | `{"room_number", "beds": int >0, "price_per_night": >0}` (duplicate room → 409) |
| GET | `/rooms` / `/rooms/<id>` | List / fetch rooms (with numbered beds) |
| GET | `/rooms/<id>/availability?check_in=&check_out=` | Free bed numbers for the range |
| POST | `/bookings` | `{"guest_name", "room_id", "bed_number", "check_in", "check_out"}` — overlapping bed booking → 409; total = nights × price |
| GET | `/bookings` | List bookings, optionally `?room_id=` and/or `?status=` |
| GET | `/bookings/<id>` | Fetch one booking |
| POST | `/bookings/<id>/check-in` | booked → checked_in |
| POST | `/bookings/<id>/check-out` | checked_in → checked_out |
| POST | `/bookings/<id>/cancel` | Cancel a booked booking (frees the bed) |
| GET | `/occupancy?date=YYYY-MM-DD` | Total/occupied/available beds and percent for that date |

Validation errors return `400` with `{"error": "..."}`; unknown ids
`404`; duplicate rooms, double-booked beds and illegal status changes
`409`.

## Run tests

```bash
python -m pytest tests/test_hostel_api.py -v
```
