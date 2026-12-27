# Parking Garage API

A small Flask API for a parking garage: standard / EV / accessible
spots, entry and exit tickets, hourly billing with a daily cap, and
live occupancy.

## Pricing rules

Billing is per started hour (minimum 1), with the daily cap applied
per 24-hour block.

| Spot type | Spots | Hourly | Daily cap |
| --- | --- | --- | --- |
| standard | 20 | $3.00 | $24 |
| ev | 5 | $4.50 | $36 |
| accessible | 3 | $2.00 | $16 |

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| GET | `/health` | Health check |
| GET | `/rates` | Capacities, rates, caps |
| POST | `/tickets/entry` | Enter (`plate`, optional `spot_type`, `entry_time` ISO) |
| POST | `/tickets/<id>/exit` | Exit (optional `exit_time` ISO), returns charge |
| GET | `/tickets/<id>` | One ticket |
| GET | `/tickets?status=` | List tickets |
| GET | `/occupancy` | Occupied/available per spot type |
| GET | `/summary` | Counts, revenue, revenue by spot type |

Errors: `400` validation (incl. exit before entry), `404` unknown
ticket, `409` plate already inside / section full / ticket closed.

## Run

```bash
cd ~/workspace/daily-builds
~/workspace/db-venv/bin/python -m parking_garage_api.demo
~/workspace/db-venv/bin/python -m pytest tests/test_parking_garage_api.py -q
```
