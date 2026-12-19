# dance_studio_api

Flask API for a dance studio: a studio room and an instructor each cannot be
double-booked (409), partner styles (salsa, tango) must be booked in even
numbers of seats (400 otherwise), capacity/duplicate bookings return 409,
cancellations free seats, and revenue breaks down by class and style.

## Endpoints
- `POST /classes` `{title, instructor, studio, date, start_hour, duration_hours, capacity, price, style, level?}`
- `GET /classes?instructor=&studio=&date=&style=&level=`, `GET /classes/<id>`
- `POST /bookings` `{class_id, customer, seats?}` — total = price x seats
- `GET /bookings?class_id=`, `GET /bookings/<id>`, `POST /bookings/<id>/cancel`
- `GET /revenue`

Run: `python dance_studio_api/demo.py` · Tests: `pytest tests/test_dance_studio_api.py -q`

Demo result: Salsa Social ($15) booked for a pair ($30) and Ballet Barre
($12) booked for 3 ($36); 3 seats for salsa is rejected with 400. Total
revenue $66 across 5 dancers.
