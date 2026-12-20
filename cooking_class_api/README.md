# cooking_class_api

Flask API for cooking classes: a single kitchen, so classes cannot overlap
(409), bookings limited by cooking stations (409 when full), dietary
requirements per booking, ingredient cost per seat must stay below the seat
price, cancellations free stations, and revenue reports ingredient cost and
gross profit by class and cuisine.

## Endpoints
- `POST /classes` `{title, chef, cuisine, date, start_hour, duration_hours, stations, price, ingredient_cost_per_seat?, level?}`
- `GET /classes?chef=&cuisine=&date=&level=`, `GET /classes/<id>`
- `POST /bookings` `{class_id, customer, seats?, dietary?}` — total = price x seats
- `GET /bookings?class_id=`, `GET /bookings/<id>`, `POST /bookings/<id>/cancel`
- `GET /revenue`

Run: `python cooking_class_api/demo.py` · Tests: `pytest tests/test_cooking_class_api.py -q`

Demo result: Handmade Pasta ($70) booked for 2 ($140) and Sushi Basics ($85)
booked for 1; an overlapping class is rejected with 409. Total revenue $225,
ingredient cost $66, gross profit $159.
