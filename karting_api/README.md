# karting_api

Flask API for a karting track: one track, so heats cannot overlap (409,
minute-level start times), bookings limited by kart count (409 when full),
a minimum driver height per heat, duplicate bookings rejected (409),
cancellations free karts, and revenue with drivers and total driver-laps.

## Endpoints
- `POST /heats` `{title, date, start_hour, start_minute?, duration_minutes, karts, price_per_driver, min_height_cm?, laps?}`
- `GET /heats?date=`, `GET /heats/<id>`
- `POST /bookings` `{heat_id, customer, drivers?, shortest_height_cm}`
- `GET /bookings?heat_id=`, `GET /bookings/<id>`, `POST /bookings/<id>/cancel`
- `GET /revenue`

Run: `python karting_api/demo.py` · Tests: `pytest tests/test_karting_api.py -q`

Demo result: Morning Sprint ($25/driver) booked for 4 ($100) and Junior Heat
($18/driver) booked for 2 ($36); a 130cm driver on the 140cm heat is
rejected with 400. Total revenue $136, 104 driver-laps.
