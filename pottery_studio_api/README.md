# pottery_studio_api

Flask API for a pottery studio: workshops limited by the number of wheels,
an instructor cannot teach two overlapping workshops (409), duplicate or
over-capacity bookings return 409, cancellations free wheels, and revenue
reports seats sold and total clay needed.

## Endpoints
- `POST /workshops` `{title, instructor, date, start_hour, duration_hours, wheels, price, level?, clay_kg_per_person?}`
- `GET /workshops?instructor=&date=&level=`, `GET /workshops/<id>`
- `POST /bookings` `{workshop_id, customer, seats?}` — total = price x seats
- `GET /bookings?workshop_id=`, `GET /bookings/<id>`, `POST /bookings/<id>/cancel`
- `GET /revenue`

Run: `python pottery_studio_api/demo.py` · Tests: `pytest tests/test_pottery_studio_api.py -q`

Demo result: Wheel Basics ($45) booked for 2 ($90) and Glazing Night ($30)
booked for 3 ($90); an overlapping workshop for the same instructor is
rejected with 409. Total revenue $180, 7.5kg of clay.
