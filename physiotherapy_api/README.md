# physiotherapy_api

Flask API for a physiotherapy clinic: therapists, appointments with
therapist/patient slot-conflict checks, cancel/complete transitions and
a patient summary list. In-memory store.

## Endpoints
- `POST /therapists` — `{name, specialty?}` → 201 (409 on duplicate name)
- `GET /therapists`, `GET /therapists/<id>`
- `POST /appointments` — `{patient_name, therapist_id, date, time, duration_minutes?, reason?}` → 201 (409 on overlap)
- `GET /appointments?therapist_id=&date=&status=`, `GET /appointments/<id>`
- `POST /appointments/<id>/cancel`, `POST /appointments/<id>/complete`
- `GET /patients` — per-patient scheduled/completed/cancelled counts

Validation errors are JSON `{"error": ...}` with 400/404/409.

## Run
```
python physiotherapy_api/demo.py
pytest tests/test_physiotherapy_api.py
```
