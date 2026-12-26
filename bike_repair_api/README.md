# Bike Repair API

A tiny REST bike-workshop API built with Flask. Jobs live in an
in-memory store (fresh on every app start).

## Why

A workshop day is finite: four jobs a day, each a fixed-price service
(tune-up, brakes, gears, wheel true, puncture, full overhaul). Urgent
jobs pay 50% extra labour while parts are passed through at cost, and
jobs move booked → in_progress → completed so a bike is never billed
before it is on the stand. Revenue counts completed jobs only.

## Usage

```bash
pip install flask
python bike_repair_api/demo.py
```

The demo books an urgent full overhaul with 4000 of parts
(9000 × 1.5 + 4000 = 17500), fills the day, shows the fifth job
rejected 409, starts and completes the overhaul and reports revenue.
Headline output:

```
Job 1: full_overhaul on a road bike, urgent=True, parts 4000, price 17500.0
```

To run for real: `flask --app "bike_repair_api.bike_repair_api:create_app" run`

## API

| Method | Route | Description |
| ------ | ----- | ----------- |
| GET | `/services` | Service prices, bike types, urgent surcharge, jobs per day |
| POST | `/jobs` | `{"customer_name", "service", "bike_type", "date", "urgent"?, "parts_cost"?}` — full day → 409 |
| GET | `/jobs` / `/jobs/<id>` | List (optional `?status=`, `?service=`, `?bike_type=`, `?date=`, `?urgent=true/false`) / fetch |
| POST | `/jobs/<id>/start` | Booked → in_progress |
| POST | `/jobs/<id>/complete` | In_progress → completed |
| POST | `/jobs/<id>/cancel` | Booked/in_progress → cancelled, frees the day slot |
| GET | `/revenue` | Completed count, total revenue, urgent jobs, revenue by service |

Validation errors return `400` with `{"error": "..."}`; unknown ids
`404`; full days and illegal status changes `409`.

## Run tests

```bash
python -m pytest tests/test_bike_repair_api.py -v
```
