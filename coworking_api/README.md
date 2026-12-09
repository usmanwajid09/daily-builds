# coworking_api

Flask API for a coworking space: desks/rooms with capacity, time
bookings with overlap-conflict checks, cancellation (which frees the
slot) and per-day availability. In-memory store.

## Endpoints
- `POST /spaces` — `{name, kind?, capacity?}` → 201 (409 on duplicate name)
- `GET /spaces`, `GET /spaces/<id>`
- `GET /spaces/<id>/availability?date=YYYY-MM-DD`
- `POST /bookings` — `{space_id, member_name, date, start_time, end_time, attendees?}` → 201 (409 on overlap or over capacity)
- `GET /bookings?space_id=&date=&status=`, `GET /bookings/<id>`
- `POST /bookings/<id>/cancel`

Validation errors are JSON `{"error": ...}` with 400/404/409.

## Run
```
python coworking_api/demo.py
pytest tests/test_coworking_api.py
```
