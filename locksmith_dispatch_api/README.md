# Locksmith Dispatch API

A small Flask API for a locksmith business: a fixed service menu,
emergency surcharges, technician dispatch with a per-day job cap, and a
revenue summary (revenue counts only completed jobs).

## Pricing rules

| Service | Base price |
| --- | --- |
| lockout | $75 |
| rekey | $60 |
| lock_install | $120 |
| safe_opening | $180 |
| key_duplication | $15 |

Emergency jobs add a 50% surcharge on the base price.

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| GET | `/health` | Health check |
| GET | `/services` | Service menu + surcharge rate |
| POST | `/technicians` | Add technician (`name`, optional `daily_cap`, default 6) |
| GET | `/technicians` | List technicians |
| POST | `/jobs` | Create job (`customer`, `service`, `address`, optional `emergency`, `date`) |
| GET | `/jobs?status=` | List jobs, optionally filtered |
| GET | `/jobs/<id>` | One job |
| POST | `/jobs/<id>/dispatch` | Assign `technician_id` (409 if daily cap reached) |
| POST | `/jobs/<id>/complete` | Complete a dispatched job |
| POST | `/jobs/<id>/cancel` | Cancel a non-completed job |
| GET | `/summary` | Counts, revenue, revenue by service |

Errors: `400` validation, `404` unknown job/technician, `409` bad state
transition or daily cap reached.

## Run

```bash
cd ~/workspace/daily-builds
~/workspace/db-venv/bin/python -m locksmith_dispatch_api.demo
~/workspace/db-venv/bin/python -m pytest tests/test_locksmith_dispatch_api.py -q
```
