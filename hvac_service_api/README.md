# hvac_service_api

Flask API for HVAC service appointments, in-memory store. Price =
(service base + system surcharge) x units; contract customers get
20% off. One active appointment per date+time slot.

## Endpoints
- `GET /prices`
- `POST /appointments` {customer, service, system_type=split_ac,
  units=1, date, time, contract=false} -> 201
- `GET /appointments?status=booked|completed|cancelled`
- `GET /appointments/<id>`
- `POST /appointments/<id>/complete`, `POST /appointments/<id>/cancel`
- `GET /revenue`, `GET /summary`

Services: maintenance, repair, installation, duct_cleaning,
refrigerant_refill. Systems: split_ac, central, furnace, heat_pump.
Errors: 400 invalid input, 404 unknown appointment, 409 slot clash
or illegal status transition.

## Run
```bash
python -m hvac_service_api.demo
python -m pytest tests/test_hvac_service_api.py -q
```
