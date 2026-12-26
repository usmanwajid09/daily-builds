# electrician_api

Flask API for electrician bookings, in-memory store. Price = service
base + 1500 per extra hour beyond the first; emergency call-outs x1.5.
One active job per date+time slot.

## Endpoints
- `GET /prices`
- `POST /jobs` {customer, service, date, time, hours=1, emergency=false} -> 201
- `GET /jobs?status=booked|completed|cancelled`, `GET /jobs/<id>`
- `POST /jobs/<id>/complete`, `POST /jobs/<id>/cancel`
- `GET /revenue`, `GET /summary`

Services: wiring, panel_upgrade, lighting, repair, inspection,
outlet_install. Errors: 400 invalid input, 404 unknown job,
409 slot clash or illegal status transition.

## Run
```bash
python -m electrician_api.demo
python -m pytest tests/test_electrician_api.py -q
```
