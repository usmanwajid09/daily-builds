# flight_tracker_api

A small Flask REST API for tracking mock flight status: flights with
route, departure/arrival times and status, search by route or flight
number, delay updates, and on-time percentage per airline. A flight
counts as on time when its status is on_time, departed or arrived and
its delay is 15 minutes or less.

All data lives in memory — nothing is written to disk — and every response
is JSON.

## Endpoints

| Method | Path | Description |
| ------ | ---- | ----------- |
| POST | `/flights` | Add a flight: `{"flight_number", "airline", "origin", "destination", "departure": "YYYY-MM-DDTHH:MM", "arrival": "YYYY-MM-DDTHH:MM", "status"?, "delay_minutes"?}` |
| GET | `/flights` | List/search flights; filters: `flight_number`, `airline`, `origin`, `destination`, `status` |
| GET | `/flights/<id>` | One flight |
| PATCH | `/flights/<id>/status` | Update status and/or delay: `{"status"?, "delay_minutes"?}` |
| DELETE | `/flights/<id>` | Remove a flight |
| GET | `/stats/airlines` | Per-airline flight counts and on-time % |

Statuses: `scheduled`, `on_time`, `delayed`, `departed`, `arrived`,
`cancelled`.

Errors: `400` for bad input (bad datetime, arrival before departure,
unknown status, negative delay), `404` for a missing flight.

## How to run

```bash
python flight_tracker_api/demo.py
```

Or start the API yourself:

```python
from flight_tracker_api.app import create_app
app = create_app()
app.run(port=5000)
```

## Example output

```
Added 5 flights.

Flights LHE -> ISB: 2
  - PK301 (PIA): on_time, delay 0 min
  - ER701 (SereneAir): on_time, delay 10 min

Search by flight number PK302: delayed, delay 45 min
Updated PK302 -> departed, delay 50 min, on_time=False

On-time % per airline:
  - PIA: 1/3 on time (33.3%)
  - SereneAir: 2/2 on time (100.0%)
```

## Tests

```bash
python -m pytest tests/test_flight_tracker_api.py -q
```

10 tests: flight creation and validation, route/flight-number/status
search, status and delay updates, the 15-minute on-time rule, delete,
and per-airline on-time stats.
