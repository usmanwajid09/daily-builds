# planetarium_api

Flask API for a planetarium: shows (title, date, start time, duration,
seats, price) with time-clash detection (409), seat bookings that reject
overfull shows (409), a per-day schedule listing sorted by start time,
cancellations that free seats, and revenue totals.

## Endpoints
- `POST /shows` `{title, date, start_hour, start_minute?, duration_minutes?, seats, price?}` — 409 on time clash
- `GET /shows?date=`, `GET /shows/<id>`, `POST /shows/<id>/cancel` (cancels its bookings)
- `GET /schedule?date=YYYY-MM-DD` — scheduled shows for a day, in start order
- `POST /bookings` `{show_id, customer, seats}`
- `GET /bookings?show_id=`, `GET /bookings/<id>`, `POST /bookings/<id>/cancel`
- `GET /revenue`

Run: `python -m planetarium_api.demo` · Tests: `pytest tests/test_planetarium_api.py -q`

Demo result: two shows scheduled (18:00 Journey to Mars, 19:30 Black
Holes), an 18:30 show rejected with 409 for clashing, 4 seats booked for
$48, a 100-seat booking rejected with 409, schedule and revenue printed.
