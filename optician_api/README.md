# optician_api

Flask API for an optician: optometrists and eye-test appointments
(routine / contact_lens / diabetic / child, each with its own fee),
slot-conflict checks and cancel/complete transitions. In-memory store.

## Endpoints
- `POST /optometrists` — `{name}` → 201 (409 on duplicate name)
- `GET /optometrists`, `GET /optometrists/<id>`
- `POST /appointments` — `{patient_name, optometrist_id, date, time, test_type?, duration_minutes?}` → 201 (409 on overlap)
- `GET /appointments?date=&optometrist_id=&status=`, `GET /appointments/<id>`
- `POST /appointments/<id>/cancel`, `POST /appointments/<id>/complete`

Validation errors are JSON `{"error": ...}` with 400/404/409.

## Run
```
python optician_api/demo.py
pytest tests/test_optician_api.py
```
