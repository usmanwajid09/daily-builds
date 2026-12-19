# surf_school_api

Flask API for a surf school: daylight-only lessons (06:00-19:00), instructor
clash checks (409), a minimum student age per lesson, optional wetsuit hire
at $8 each on top of the seat price, capacity/duplicate booking checks (409),
cancellations, and revenue with students and wetsuit rentals.

## Endpoints
- `POST /lessons` `{title, instructor, date, start_hour, duration_hours, capacity, price, level?, min_age?, board_included?}`
- `GET /lessons?instructor=&date=&level=`, `GET /lessons/<id>`
- `POST /bookings` `{lesson_id, customer, seats?, youngest_age, wetsuit_count?}`
- `GET /bookings?lesson_id=`, `GET /bookings/<id>`, `POST /bookings/<id>/cancel`
- `GET /revenue`

Run: `python surf_school_api/demo.py` · Tests: `pytest tests/test_surf_school_api.py -q`

Demo result: First Waves ($60) booked for 2 plus 2 wetsuits ($136) and Reef
Break ($90) booked for 1; a 10-year-old on the 14+ lesson is rejected with
400. Total revenue $226.
