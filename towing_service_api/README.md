# Towing Service API

A small Flask API for a towing company: distance pricing, vehicle-class
multipliers, an after-hours surcharge, and truck availability (one
active job per truck).

## Pricing rules

Price = ($65 hook-up + $3.50 × `distance_km`) × class multiplier,
plus 40% if after hours (pickup before 06:00 or from 22:00, or pass
`after_hours: true` directly).

| Vehicle class | Multiplier |
| --- | --- |
| motorcycle | 0.8 |
| car | 1.0 |
| suv | 1.25 |
| truck | 1.6 |

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| GET | `/health` | Health check |
| GET | `/rates` | Fees, multipliers, surcharge |
| POST | `/trucks` | Add a tow truck (`name`) |
| GET | `/trucks` | Trucks with `available` flag |
| POST | `/requests` | New tow (`customer`, `vehicle_class`, `distance_km`, optional `pickup_hour` / `after_hours`) |
| GET | `/requests?status=` | List requests |
| GET | `/requests/<id>` | One request |
| POST | `/requests/<id>/assign` | Assign `truck_id` (409 if truck busy) |
| POST | `/requests/<id>/complete` | Complete an assigned tow |
| POST | `/requests/<id>/cancel` | Cancel a non-completed tow |
| GET | `/summary` | Counts, revenue, truck availability |

Errors: `400` validation, `404` unknown request/truck, `409` busy
truck or bad state transition.

## Run

```bash
cd ~/workspace/daily-builds
~/workspace/db-venv/bin/python -m towing_service_api.demo
~/workspace/db-venv/bin/python -m pytest tests/test_towing_service_api.py -q
```
