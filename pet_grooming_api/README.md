# pet_grooming_api

Flask API for pet grooming: groomers, appointments priced by service
and pet size (small ×1.0, medium ×1.25, large ×1.5), groomer
slot-conflict checks and cancel/complete transitions. In-memory store.

## Endpoints
- `POST /groomers` — `{name}` → 201 (409 on duplicate name)
- `GET /groomers`, `GET /groomers/<id>`, `GET /pricing`
- `POST /appointments` — `{pet_name, owner_name, pet_size, service, groomer_id, date, time, duration_minutes?}` → 201 (409 on overlap)
- `GET /appointments?groomer_id=&date=&status=`, `GET /appointments/<id>`
- `POST /appointments/<id>/cancel`, `POST /appointments/<id>/complete`

Validation errors are JSON `{"error": ...}` with 400/404/409.

## Run
```
python pet_grooming_api/demo.py
pytest tests/test_pet_grooming_api.py
```
