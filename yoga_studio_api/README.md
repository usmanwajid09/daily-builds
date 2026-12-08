# yoga_studio_api

Flask API for yoga studio sessions by level (beginner/intermediate/
advanced/all) and instructor, with capacity-limited booking (409 when
full). In-memory store; schedule sorted by day then time.

## Endpoints
- `POST /sessions` — `{title, instructor, level?, day, time, capacity?}` → 201
- `GET /sessions?day=&level=&instructor=` — schedule/filter (level also matches `all`)
- `GET /sessions/<id>`
- `POST /sessions/<id>/book` — `{member_name}` (409 if full or already booked)
- `POST /sessions/<id>/cancel` — `{member_name}` (404 if no booking)

Validation errors are JSON `{"error": ...}` with 400/404/409.

## Run
```
python yoga_studio_api/demo.py
pytest tests/test_yoga_studio_api.py
```
