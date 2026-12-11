# locksmith_api

Flask API for a locksmith: service requests (lockout £45, rekey
£60, install £90; emergency call-outs ×1.5), technician assignment
with a one-active-job-per-technician guard, and completion that
adds parts cost to the charge. In-memory store.

## Endpoints
- `POST /technicians` — `{name}` → 201 (409 on duplicate); `GET /technicians` shows who is busy
- `POST /requests` — `{customer, address, service, emergency}` → 201, status `pending`
- `GET /requests?status=&service=`, `GET /requests/<id>`
- `POST /requests/<id>/assign` — `{technician_id}` (409 if not pending or technician busy)
- `POST /requests/<id>/complete` — `{parts_cost}` → total = charge + parts
- `POST /requests/<id>/cancel` — pending/assigned only
- `GET /revenue` — completed jobs, revenue, open jobs

Validation errors are JSON `{"error": ...}` with 400/404/409.

## Run
```
python locksmith_api/demo.py
pytest tests/test_locksmith_api.py
```
