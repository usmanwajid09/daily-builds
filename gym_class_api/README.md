# gym_class_api

Flask API for gym classes with fixed capacity and a waitlist: booking a
full class waitlists the member, and cancelling a booked spot promotes
the first waitlisted member. In-memory store.

## Endpoints
- `POST /classes` — `{name, instructor, day, time, capacity}` → 201
- `GET /classes?day=&instructor=` — list/filter
- `GET /classes/<id>`
- `POST /classes/<id>/book` — `{member_name}` → booked or waitlisted (409 if already in)
- `POST /classes/<id>/cancel` — `{member_name}` → cancelled + promoted member (404 if no booking)
- `GET /classes/<id>/roster` — booked, waitlist, spots_left

Validation errors are JSON `{"error": ...}` with 400/404/409.

## Run
```
python gym_class_api/demo.py
pytest tests/test_gym_class_api.py
```
