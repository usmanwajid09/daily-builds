# Storage Unit API

A small Flask API for a self-storage facility: priced unit sizes,
rent/release, occupancy, monthly revenue, and overdue flagging once a
tenant's paid-through date passes.

## Pricing rules

| Size | Area | Monthly price |
| --- | --- | --- |
| small | 5x5 ft | $60 |
| medium | 10x10 ft | $110 |
| large | 10x15 ft | $180 |
| xl | 10x20 ft | $260 |

Renting 6+ months upfront earns a 10% discount. `paid_through` is
`start_date + 30 × months` days; a rented unit past that date is
`overdue` (check with `?as_of=YYYY-MM-DD`, default today).

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| GET | `/health` | Health check |
| GET | `/sizes` | Size/price catalogue |
| POST | `/units` | Add unit (`code`, `size`); duplicate code → 409 |
| GET | `/units?status=&overdue=true&as_of=` | List units |
| GET | `/units/<id>?as_of=` | One unit |
| POST | `/units/<id>/rent` | Rent (`tenant`, `months`, optional `start_date`) |
| POST | `/units/<id>/release` | Release a rented unit |
| GET | `/summary?as_of=` | Occupancy %, monthly revenue, collected, overdue count |

Errors: `400` validation, `404` unknown unit, `409` duplicate code /
already rented / not rented.

## Run

```bash
cd ~/workspace/daily-builds
~/workspace/db-venv/bin/python -m storage_unit_api.demo
~/workspace/db-venv/bin/python -m pytest tests/test_storage_unit_api.py -q
```
